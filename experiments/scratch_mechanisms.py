"""Matched scratch mechanism study, read-only on training runs.

Fixed game-aligned validation positions. Human trajectory if retained; engine
step zero reconstructed and verified, selected/final retained checkpoints;
additional archived engine snapshots discovered without pretending missing
weights are recoverable. Diagnostic gradients do not update parameters.
"""
import argparse, hashlib, math, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import chess
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from experiments import engine_from_scratch as e
from experiments.human_from_scratch import verify_data, collect
from experiments.allie_behavior import read_rows, atomic_npz
from experiments.allie_error import replay_tasks
from experiments.verify import BaseHead
from experiments.checkpoint_evaluation import cka

NAMES=("capture","gives_check","destination_attacked","source_pinned","castling","promotion")
STAGES=("board","board_pair","initial_action","context","residual_action","final_action")
TARGETS=("engine","human")
DATA=None
META=None
OUT=None
PROBE=None

def prepare(hf,engine_root,out,meta,n):
    p=out/"probe.npz"
    folder=engine_root/"data"/"val"
    with np.load(folder/"targets.npz",allow_pickle=False) as z:
        allids=z["ids"];games=z["games"]
    ix=np.sort(np.random.default_rng(e.SEED+60).choice(len(allids),n,replace=False))
    ids=allids[ix]
    ds=e.unpack(folder)
    audit=e.read(hf/"distribution_audit.json");raw=e.read(hf/"allie_raw_schema.json")
    src=Path(audit["inputs"]["allie"]["path"]);rp=Path(raw["path"]);ap=hf/"allie_history_alignment.parquet"
    for path,h in ((src,meta["allie_sha256"]),(rp,meta["raw_sha256"]),(ap,meta["alignment_sha256"])):
        if e.sha(path)!=h:raise ValueError("diagnostic source changed")
    al=pq.read_table(ap,columns=["row_index","matches","raw_game_index","game_id","ply","oldest_board"])
    selected=al.take(pa.array(ids))
    tasks,human,counts,_=replay_tasks(rp,read_rows(src,ids),selected)
    if not np.array_equal(human,ds["labels"][ix]) or not np.array_equal(counts,ds["counts"][ix]):
        raise ValueError("diagnostic labels not aligned")
    labels=[]
    for i,prefix,uci in tasks:
        b=chess.Board()
        for u in prefix:b.push_uci(u)
        for u in uci:
            m=chess.Move.from_uci(u)
            if m not in b.legal_moves:raise ValueError("illegal probe move")
            labels.append([b.is_capture(m),b.gives_check(m),b.is_attacked_by(not b.turn,m.to_square),
                b.is_pinned(b.turn,m.from_square),b.is_castling(m),bool(m.promotion)])
    groups=np.repeat(games[ix],counts.astype(np.int64))
    gs=np.random.default_rng(e.SEED+61).permutation(np.unique(groups))
    cut=int(.7*len(gs))
    train=np.isin(groups,gs[:cut])
    if not train.any() or train.all():raise ValueError("empty probe split")
    rng=np.random.default_rng(e.SEED+62)
    ac=np.sort(rng.choice(len(labels),min(2048,len(labels)),replace=False))
    bc=np.sort(rng.choice(n*64,min(4096,n*64),replace=False))
    payload=dict(ix=ix,ids=ids,games=games[ix],labels=np.asarray(labels,np.float32),
        train=train,action_cka_indices=ac,board_cka_indices=bc)
    if p.exists():
        with np.load(p,allow_pickle=False) as z:
            for k,v in payload.items():
                if not np.array_equal(z[k],v):raise ValueError("probe configuration changed")
    else:atomic_npz(p,**payload)
    return p

def init_worker(engine_root,out,meta,threads):
    global DATA,META,OUT,PROBE
    torch.set_num_threads(threads);torch.set_num_interop_threads(1)
    OUT=Path(out);META=meta
    folder=Path(engine_root)/"data"/"val";DATA=e.unpack(folder)
    with np.load(folder/"targets.npz",allow_pickle=False) as z:
        DATA["engine"]=z["engine"]
    with np.load(OUT/"probe.npz",allow_pickle=False) as z:
        PROBE={k:z[k] for k in z.files}

def batch(ix):
    x,own,opp,a,h=e.inputs(DATA,ix)
    own.fill_(e.ELO);opp.fill_(e.ELO)
    en=torch.from_numpy(DATA["engine"][ix].astype(np.int64))
    return x,own,opp,a,{"human":h,"engine":en}

def load_model(task):
    arm,kind,seed,step,path,expected,initial_hash=task
    m,h=e.initial(kind,seed)
    if e.encoder_digest(m)!=initial_hash:raise ValueError("initial encoder mismatch")
    if path:
        if e.sha(Path(path))!=expected:raise ValueError("checkpoint changed")
        st=torch.load(path,weights_only=True,map_location="cpu")
        if st["step"]!=step or st["identity"][:2]!=[kind,seed] or st["initial_encoder_sha256"]!=initial_hash:
            raise ValueError("checkpoint identity mismatch")
        m.load_state_dict(st["encoder"]);h.load_state_dict(st["head"])
    return m.eval(),h.eval()

def scorer(h,c,mask):
    return h.fc2(h.act(h.fc1(h.ln(c)))).squeeze(-1).masked_fill(~mask,-torch.inf)

def gather(b,ix):return b.gather(1,ix[...,None].expand(-1,-1,b.shape[-1]))

def representations(h,kind,b,a):
    mask=a["action_mask"]
    pair=torch.cat((gather(b,a["src_sq"]),gather(b,a["dst_sq"])),dim=-1)
    z=e.score(h,b,a)
    reps={"board":b,"board_pair":pair}
    if kind=="BASE":
        u=gather(h.proj_sq_from(b),a["src_sq"]);v=gather(h.proj_sq_to(b),a["dst_sq"])
        reps["final_action"]=u*v # bilinear scoring feature, not an action token
        return z,reps,None,None
    m=h.constructor(b,a["src_sq"],a["dst_sq"],a["promo_type"])
    reps["initial_action"]=m
    if kind=="LOCAL-FFN":
        c=m+h.ffn(h.norm(m))
        torch.testing.assert_close(scorer(h,c,mask)[mask],z[mask],atol=1e-4,rtol=1e-4)
        reps["final_action"]=c
        return z,reps,None,None
    att=h.cross_attention;n,l,d=m.shape
    def split(x):return x.reshape(n,-1,att.num_heads,att.head_dim).transpose(1,2)
    q=split(att.q_proj(att.ln_q(b.mean(1,keepdim=True) if kind=="GLOBAL" else m)))
    k=split(att.k_proj(b));v=split(att.v_proj(b))
    w=(q@k.transpose(-2,-1)/math.sqrt(att.head_dim)).softmax(-1)
    ctx=att.out_proj((w@v).transpose(1,2).reshape(n,-1,d))
    uniform=att.out_proj(v.mean(2).reshape(n,1,d)).expand(-1,l,-1)
    if kind=="GLOBAL":
        w=w.expand(-1,-1,l,-1);ctx=ctx.expand(-1,l,-1)
    u=m+ctx;c=u+att.ffn(att.ln_ffn(u))
    torch.testing.assert_close(scorer(h,c,mask)[mask],z[mask],atol=1e-4,rtol=1e-4)
    reps.update(context=ctx,residual_action=u,final_action=c)
    mean=(ctx*mask[...,None]).sum(1,keepdim=True)/mask.sum(1)[:,None,None]
    # Deterministic cyclic permutation among legal moves, never across positions.
    perm=(torch.arange(l)[None,:]+1)%mask.sum(1)[:,None]
    cyclic=gather(ctx,perm)
    def altered(v):
        u=m+v
        return scorer(h,u+att.ffn(att.ln_ffn(u)),mask)
    inter={"shared":altered(mean),"zero":altered(torch.zeros_like(ctx)),
           "cyclic":altered(cyclic),"uniform":altered(uniform)}
    return z,reps,w,inter

def rank_stats(x):
    t=torch.from_numpy(x).double()
    mu=t.mean(0);c=t-mu
    eig=torch.linalg.eigvalsh(c.T@c).clamp_min(0)
    total=eig.sum()
    if total>0:
        p=eig/total;rank=float(torch.exp(-(p*p.clamp_min(1e-30).log()).sum()))
    else:rank=0.
    return {"effective_rank":rank,"mean_norm":float(t.norm(dim=-1).mean()),"centered_variance":float(total/max(1,len(t)-1))}

def probe_scores(x):
    # Balanced ridge linear probe: equal class weight; train-only normalization;
    # fixed regularization, same game-disjoint folds for all representations.
    train=torch.from_numpy(PROBE["train"]);test=~train
    x=torch.from_numpy(x).double();labels=torch.from_numpy(PROBE["labels"]).double()
    mu=x[train].mean(0);sd=x[train].std(0,unbiased=False).clamp_min(1e-5)
    x=(x-mu)/sd
    x=torch.cat((x,torch.ones(len(x),1,dtype=x.dtype)),1)
    xt=x[train];out={}
    for j,name in enumerate(NAMES):
        y=labels[:,j];yt=y[train];yv=y[test].bool()
        pos=int(yt.sum());neg=len(yt)-pos;tp=int(yv.sum());tn=len(yv)-tp
        base={"train_positive":pos,"train_negative":neg,"test_positive":tp,"test_negative":tn}
        if min(pos,neg,tp,tn)<5:
            out[name]={**base,"status":"insufficient_class_support"};continue
        w=torch.where(yt>0,.5/pos,.5/neg)
        xtw=xt*w.sqrt()[:,None]
        reg=torch.eye(x.shape[1],dtype=x.dtype)*.01;reg[-1,-1]=0
        beta=torch.linalg.solve(xtw.T@xtw+reg,xt.T@(w*yt))
        pred=x[test]@beta>=.5
        out[name]={**base,"balanced_accuracy":float((pred[yv].double().mean()+(~pred[~yv]).double().mean())/2)}
    return out

def grad_stats(m,h,target):
    # Same fixed 128 validation positions, identical 32-position batches;
    # pre-clipping gradients of mean CE. No optimizer, no weight changes.
    names=[(n,p) for n,p in m.named_parameters() if p.requires_grad]
    names += [("policy_head."+n,p) for n,p in h.named_parameters() if p.requires_grad]
    accum={};board=[];losses=[]
    for ix in np.array_split(PROBE["ix"][:min(128,len(PROBE["ix"]))],4):
        if not len(ix):continue
        m.zero_grad(set_to_none=True);h.zero_grad(set_to_none=True)
        x,own,opp,a,ys=batch(ix);b=e.board_features(m,x,own,opp);b.retain_grad()
        loss=F.cross_entropy(e.score(h,b,a),ys[target]);loss.backward()
        losses.append(float(loss.detach()))
        board.append(float(b.grad.square().mean().sqrt()))
        groups={}
        for name,p in names:
            if name.startswith("policy_head."):
                group="policy_head"
                sub=".".join(name.split(".")[:2])
            elif name.startswith("transformer."):
                group="encoder_transformer"
                sub=".".join(name.split(".")[:3])
            else:group="encoder_input";sub=name.split(".")[0]
            for key in set((group,sub)):
                v=groups.setdefault(key,[0.,0,0])
                v[1]+=p.numel()
                if p.grad is not None:
                    v[0]+=float(p.grad.detach().double().square().sum());v[2]+=p.numel()
        for k,(ss,n,covered) in groups.items():
            if not math.isfinite(ss):raise ValueError("nonfinite gradient")
            accum.setdefault(k,[]).append([math.sqrt(ss),math.sqrt(ss/max(1,n)),covered/max(1,n)])
    m.zero_grad(set_to_none=True);h.zero_grad(set_to_none=True)
    return {"mean_batch_loss":float(np.mean(losses)),"board_activation_gradient_rms":float(np.mean(board)),
            "groups":{k:dict(zip(("mean_l2_norm","mean_rms","gradient_parameter_fraction"),np.mean(v,axis=0).tolist())) for k,v in accum.items()},
            "positions":min(128,len(PROBE["ix"]))}

def analyze(task):
    arm,kind,seed,step,path,expected,initial_hash=task
    folder=OUT/"checkpoints"/arm/kind/str(seed)/f"{step:06d}";folder.mkdir(parents=True,exist_ok=True)
    dest=folder/"metrics.json";rp=folder/"cka_samples.npz"
    if dest.exists() and rp.exists():
        old=e.read(dest)
        if old["source_sha256"]==expected and e.sha(rp)==old["cka_samples_sha256"]:return old
        raise ValueError("diagnostic cache mismatch")
    m,h=load_model(task)
    reps={};sums={};n_actions=0;n_pos=0
    nll={t:0. for t in TARGETS};acc={t:0. for t in TARGETS};effects={}
    with torch.no_grad():
        for lo in range(0,len(PROBE["ix"]),32):
            ix=PROBE["ix"][lo:lo+32]
            x,own,opp,a,ys=batch(ix);b=e.board_features(m,x,own,opp)
            z,rr,w,inter=representations(h,kind,b,a);mask=a["action_mask"]
            for name,v in rr.items():
                flat=v.reshape(-1,v.shape[-1]) if name=="board" else v[mask]
                reps.setdefault(name,[]).append(flat.cpu().numpy())
            n_pos+=len(ix);n_actions+=int(mask.sum())
            for t,y in ys.items():
                nll[t]+=float(F.cross_entropy(z,y,reduction="sum"));acc[t]+=int((z.argmax(1)==y).sum())
            if w is not None:
                ent=-(w*w.clamp_min(1e-30).log()).sum(-1).mean(1)
                avg=(w*mask[:,None,:,None]).sum(2,keepdim=True)/mask.sum(1)[:,None,None,None]
                sums["attention_entropy"]=sums.get("attention_entropy",0.)+float(ent[mask].sum())
                sums["attention_l1_from_mean"]=sums.get("attention_l1_from_mean",0.)+float(((w-avg).abs().sum(-1).mean(1)*mask).sum())
                for k,alt in inter.items():
                    d=effects.setdefault(k,{"flip":0.,**{t:0. for t in TARGETS}})
                    d["flip"]+=int((alt.argmax(1)!=z.argmax(1)).sum())
                    for t,y in ys.items():
                        d[t]+=float((F.cross_entropy(alt,y,reduction="none")-F.cross_entropy(z,y,reduction="none")).sum())
            v=rr["final_action"];u=F.normalize(v,dim=-1)*mask[...,None];c=mask.sum(1)
            sim=(u.sum(1).square().sum(-1)-u.square().sum((1,2)))/(c*(c-1)).clamp_min(1)
            sums["cos_sum"]=sums.get("cos_sum",0.)+float(sim[c>1].sum())
            sums["cos_n"]=sums.get("cos_n",0)+int((c>1).sum())
    flat={k:np.concatenate(v) for k,v in reps.items()}
    if len(flat["final_action"])!=len(PROBE["labels"]):raise ValueError("probe alignment")
    stats={k:rank_stats(v) for k,v in flat.items()}
    for k in ("board_pair","initial_action","final_action"):
        if k in flat:stats[k]["chess_concept_probes"]=probe_scores(flat[k])
    samples={k:v[PROBE["board_cka_indices"] if k=="board" else PROBE["action_cka_indices"]] for k,v in flat.items()}
    within=None
    if "initial_action" in samples:
        within=cka(torch.from_numpy(samples["initial_action"]),torch.from_numpy(samples["final_action"]))
    atomic_npz(rp,**samples)
    del reps,flat,samples
    result={"arm":arm,"architecture":kind,"seed":seed,"step":step,"source":path or "reconstructed_random_initialization",
        "source_sha256":expected,"positions":n_pos,"legal_actions":n_actions,
        "representation_stats":stats,"initial_final_action_cka":within,
        "final_within_position_cosine":sums["cos_sum"]/max(1,sums["cos_n"]),
        "attention":{k:v/n_actions for k,v in sums.items() if k.startswith("attention_")},
        "context_interventions":{k:{"flip_rate":v["flip"]/n_pos,
            "delta_nll":{t:v[t]/n_pos for t in TARGETS}} for k,v in effects.items()},
        "validation":{t:{"nll":nll[t]/n_pos,"accuracy":acc[t]/n_pos} for t in TARGETS},
        "gradient_flow":{t:grad_stats(m,h,t) for t in TARGETS},
        "cka_samples":str(rp),"cka_samples_sha256":e.sha(rp)}
    e.dump(dest,result)
    print("scratch_mechanism",arm,kind,seed,step,flush=True)
    return result

def tasks_for(arm,root,summary,meta):
    tasks=[];coverage=[]
    for r in summary["runs"]:
        k,s=r["architecture"],r["seed"];folder=root/"runs"/k/f"seed-{s}"
        initial=r["initial_encoder_sha256"];available={0:(None,initial)}
        # Exact step 0 is reproducible with the verified original initializer.
        best=Path(r["best_checkpoint"])
        if e.sha(best)!=r["best_sha256"]:raise ValueError("best changed")
        available[r["best_step"]]=(str(best),r["best_sha256"])
        final=folder/"resume.pt"
        if not final.exists():raise ValueError("final checkpoint missing")
        available[r["steps"]]=(str(final),e.sha(final))
        for p in sorted((folder/"trajectory").glob("step-*.pt")):
            step=int(p.stem.split("-")[-1])
            if step not in meta["checkpoints"]:continue
            expected=next((v["sha256"] for v in r.get("trajectory",[]) if v["step"]==step),None)
            actual=e.sha(p)
            if expected is not None and expected!=actual:raise ValueError("archived checkpoint changed")
            if step not in available:available[step]=(str(p),actual)
        # Verify endpoint snapshots (and archived intermediates in workers).
        for step,(path,expected) in sorted(available.items()):
            tasks.append((arm,k,s,step,path,expected,initial))
        coverage.append({"arm":arm,"architecture":k,"seed":s,"best_step":r["best_step"],
            "available_steps":sorted(available),"missing_steps":sorted(set(meta["checkpoints"])-set(available))})
    return tasks,coverage

def compare_cka(results,coverage):
    index={(r["arm"],r["architecture"],r["seed"],r["step"]):r for r in results}
    def compare(a,b):
        with np.load(a["cka_samples"],allow_pickle=False) as x,np.load(b["cka_samples"],allow_pickle=False) as y:
            return {k:cka(torch.from_numpy(x[k]),torch.from_numpy(y[k])) for k in sorted(set(x.files)&set(y.files))}
    trajectory=[]
    for c in coverage:
        key=(c["arm"],c["architecture"],c["seed"])
        init=index[(*key,0)]
        for step in c["available_steps"]:
            r=index[(*key,step)]
            trajectory.append({"arm":key[0],"architecture":key[1],"seed":key[2],"step":step,
                "cka_from_initial":compare(init,r)})
    roles={(c["arm"],c["architecture"],c["seed"]):c["best_step"] for c in coverage}
    cross=[]
    for seed in e.SEEDS:
        for k in e.KINDS:
            a=("engine",k,seed);b=("human",k,seed)
            steps=sorted({q[3] for q in index if q[:3]==a}&{q[3] for q in index if q[:3]==b})
            for step in steps:
                cross.append({"comparison":"matched_step_across_objectives","architecture":k,"seed":seed,"step":step,
                    "cka":compare(index[(*a,step)],index[(*b,step)])})
            cross.append({"comparison":"validation_selected_across_objectives","architecture":k,"seed":seed,
                "engine_step":roles[a],"human_step":roles[b],"cka":compare(index[(*a,roles[a])],index[(*b,roles[b])])})
        for arm in ("engine","human"):
            a=(arm,"CAH",seed)
            for k in ("BASE","LOCAL-FFN","GLOBAL"):
                b=(arm,k,seed)
                steps=sorted({q[3] for q in index if q[:3]==a}&{q[3] for q in index if q[:3]==b})
                for step in steps:
                    cross.append({"comparison":"matched_step_CAH_vs_control","arm":arm,"control":k,"seed":seed,"step":step,
                        "cka":compare(index[(*a,step)],index[(*b,step)])})
                cross.append({"comparison":"validation_selected_CAH_vs_control","arm":arm,"control":k,"seed":seed,
                    "CAH_step":roles[a],"control_step":roles[b],"cka":compare(index[(*a,roles[a])],index[(*b,roles[b])])})
    return trajectory,cross

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",default="results/human-fidelity");p.add_argument("--engine-dir");p.add_argument("--human-dir")
    p.add_argument("--workers",type=int,default=4);p.add_argument("--threads-per-worker",type=int,default=1)
    p.add_argument("--positions",type=int,default=1000);args=p.parse_args()
    if min(args.workers,args.threads_per_worker,args.positions)<1:p.error("positive budgets required")
    torch.set_num_threads(args.threads_per_worker);torch.set_num_interop_threads(1)
    hf=Path(args.output).resolve();eroot=Path(args.engine_dir).resolve() if args.engine_dir else hf/"engine_scratch_final_v2"
    hroot=Path(args.human_dir).resolve() if args.human_dir else hf/"human_scratch_matched_v1"
    meta,manifests=verify_data(eroot)
    er=e.read(eroot/"summary.json");hr=e.read(hroot/"summary.json")
    if er["config"]!=meta or hr["config"]["engine_config"]!=meta or hr["config"]["data_manifest_sha256"]!=manifests:
        raise ValueError("study provenance mismatch")
    collect(er["runs"],meta);collect(hr["runs"],meta)
    if args.positions>meta["sizes"]["val"]:p.error("positions exceed validation")
    out=hf/"scratch_mechanisms_v1";out.mkdir(exist_ok=True)
    probe=prepare(hf,eroot,out,meta,args.positions)
    et,ec=tasks_for("engine",eroot,er,meta);ht,hc=tasks_for("human",hroot,hr,meta)
    tasks=et+ht;coverage=ec+hc
    config={"protocol":"scratch_mechanisms_v1","engine_config_sha256":e.sha(eroot/"config.json"),
        "human_config_sha256":e.sha(hroot/"config.json"),"probe_sha256":e.sha(probe),
        "script_sha256":e.sha(__file__),"positions":args.positions,"tasks":tasks}
    config=__import__("json").loads(__import__("json").dumps(config))
    cp=out/"config.json"
    if cp.exists() and e.read(cp)!=config:raise ValueError("mechanism configuration changed")
    e.dump(cp,config);e.dump(out/"coverage.json",coverage)
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context("spawn"),
        initializer=init_worker,initargs=(str(eroot),str(out),meta,args.threads_per_worker)) as pool:
        fs=[pool.submit(analyze,t) for t in tasks];results=[f.result() for f in as_completed(fs)]
    results.sort(key=lambda r:(r["arm"],r["architecture"],r["seed"],r["step"]))
    trajectory,cross=compare_cka(results,coverage)
    report={"config":config,"coverage":coverage,"checkpoints":results,"cka_trajectories":trajectory,"cross_cka":cross,
        "limitations":["Validation diagnostics, not independent test evidence.",
            "Gradient flow is measured at saved weights on fixed validation batches, not historical online training gradients.",
            "Missing engine checkpoints cannot be recovered from scalar training logs; only actual retained weights and verified reconstruction at initialization are analyzed.",
            "Linear probes use a game-disjoint split within validation; fixed balanced ridge; rare classes with fewer than five examples per class/fold omitted.",
            "BASE final_action is a bilinear scoring feature, not an explicit action token; board_pair is the common source/destination probe.",
            "CKA uses fixed subsamples of aligned board/action tokens; selected checkpoints can differ in training step.",
            "Context interventions are inference-time counterfactuals, not retrained ablations. Entropy over 64 board squares."]}
    e.dump(hf/"scratch_mechanisms_summary.json",report)
    print("completed",hf/"scratch_mechanisms_summary.json",flush=True)

if __name__=="__main__":main()

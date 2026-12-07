"""Engine-only policy learning from scratch. No pretrained tensor is loaded.

Same original Maia3-5M policy-path encoder, four primary policy heads, shared random
encoder initialization per seed, game-disjoint raw-aligned ALLIE splits.
Stockfish single PV targets; higher-budget test labels check reference noise.
CPU-only, resumable annotations/training, compact data (no feature cache).
"""
import argparse, hashlib, json, math, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from multiprocessing.util import Finalize
import chess, chess.engine
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from experiments.checkpoint_study import cfg, sha, dump, SEEDS, make_head, MAIA3Model
from experiments.verify import score
from experiments.allie_behavior import read_rows, atomic_npz
from experiments.allie_error import replay_tasks, find_engine, engine_identity, engine_setup
from experiments.engine_adaptation import annotate
from experiments.end_to_end import pack_rows, unpack, inputs, board_features, digest
from experiments.allie_joint_scale import save
from experiments.allie_history import N

PROTOCOL="engine_policy_from_scratch_final_v2"
KINDS=("BASE","LOCAL-FFN","GLOBAL","CAH")
QUALITY_ROWS=1000
QUALITY_FIELDS=("wdl_regret","reference_gap","within_001","within_005")
QUALITY_ENGINE=None
QUALITY_NODES=None
FIELDS=("nll","accuracy","top3","brier","entropy")
SEED=20261214
ELO=1600
ROOT=None
META=None
DATA=None

def read(path):return json.loads(path.read_text())

def choose_splits(al,sizes):
    eligible=np.flatnonzero(al["matches"].to_numpy()==1)
    games=al["raw_game_index"].to_numpy()
    rng=np.random.default_rng(SEED)
    groups=rng.permutation(np.unique(games[eligible]))
    a,b=int(.70*len(groups)),int(.85*len(groups))
    splits={}
    for name,gg in zip(("train","val","test"),(groups[:a],groups[a:b],groups[b:])):
        pool=eligible[np.isin(games[eligible],gg)]
        if len(pool)<sizes[name]:raise ValueError("insufficient exact rows for "+name)
        splits[name]=np.sort(rng.choice(pool,sizes[name],replace=False))
    for i,u in enumerate(splits.values()):
        for v in list(splits.values())[i+1:]:
            if np.intersect1d(games[u],games[v]).size:raise ValueError("game leakage")
    return splits

def prepare(args,root,hf):
    audit=read(hf/"distribution_audit.json")
    rawinfo=read(hf/"allie_raw_schema.json")
    alignment=read(hf/"allie_history_alignment.json")
    src=Path(audit["inputs"]["allie"]["path"])
    raw=Path(rawinfo["path"]);ap=hf/"allie_history_alignment.parquet"
    for p,h in ((src,audit["inputs"]["allie"]["sha256"]),(raw,rawinfo["sha256"]),(ap,alignment["alignment_sha256"])):
        if sha(p)!=h:raise ValueError("source changed: "+str(p))
    al=pq.read_table(ap,columns=["row_index","matches","raw_game_index","game_id","ply","oldest_board"])
    if len(al)!=N or not np.array_equal(al["row_index"].to_numpy(),np.arange(N)):raise ValueError("row identity mismatch")
    sizes={"train":args.train_rows,"val":args.val_rows,"test":args.test_rows}
    splits=choose_splits(al,sizes)
    engine=find_engine(args.stockfish)
    steps=sorted({0,args.steps}|{v for v in (500,1000,2000,4000,8000,12000,16000,20000,30000,40000,50000) if v<args.steps})
    c=cfg()
    if c.history!=8 or c.include_time_info:raise ValueError("unexpected encoder config")
    meta={"protocol":PROTOCOL,"initialization":"fresh random encoder and head; never load official weights",
        "model_config":vars(c),"architectures":list(KINDS),"seeds":list(SEEDS),
        "sizes":sizes,"batch_size":args.batch_size,"steps":args.steps,"checkpoints":steps,
        "lr":args.lr,"minimum_lr":args.lr*.1,"warmup":min(500,max(1,args.steps//20)),
        "optimizer":"AdamW beta=(.9,.999), eps=1e-8, wd=.01, grad clip 3.5; warmup + cosine",
        "quality_rows":min(QUALITY_ROWS,args.test_rows),"quality_nodes":args.deep_nodes,
        "quality_protocol":"independent forced-root evaluation of union of validation-selected model argmax moves and deep reference on fixed test subset",
        "elo_inputs":[ELO,ELO],"encoder_dropout":"disabled (eval mode with gradients)",
        "engine":engine_identity(engine),"nodes":args.nodes,"deep_nodes":args.deep_nodes,
        "allie_sha256":audit["inputs"]["allie"]["sha256"],"raw_sha256":rawinfo["sha256"],
        "alignment_sha256":alignment["alignment_sha256"],
        "splits":{k:{"row_sha256":digest(v),"games":int(len(np.unique(al["raw_game_index"].to_numpy()[v])))} for k,v in splits.items()},
        "script_sha256":sha(__file__),"threads_per_worker":args.threads_per_worker,"torch":str(torch.__version__)}
    meta=json.loads(json.dumps(meta));cp=root/"config.json"
    if cp.exists() and read(cp)!=meta:raise ValueError("configuration changed; use new --run-dir")
    dump(cp,meta)
    for split,ids in splits.items():
        folder=root/"data"/split;folder.mkdir(parents=True,exist_ok=True)
        manifest=folder/"manifest.json"
        if manifest.exists():
            m=read(manifest)
            if m["ids_sha256"]!=digest(ids):raise ValueError("split identity mismatch")
            for k,v in m["hashes"].items():
                if sha(folder/k)!=v:raise ValueError("packed data changed: "+k)
            print("engine_data_ready",split,len(ids),flush=True)
            continue
        selected=al.take(pa.array(ids));rows=read_rows(src,ids)
        tasks,human,counts,_=replay_tasks(raw,rows,selected)
        # Same root legal move order as the original row. No encoder is used here.
        low=annotate(folder,tasks,ids,args.nodes,engine,args.workers)
        high=annotate(folder,tasks,ids,args.deep_nodes,engine,args.workers) if split=="test" else low
        old=np.frombuffer(b"".join(selected["oldest_board"].to_pylist()),np.uint8).reshape(len(ids),64)
        hashes={k+".npy":v for k,v in pack_rows(folder,rows.to_pylist(),old).items()}
        ds=unpack(folder)
        if not np.array_equal(ds["labels"],human) or not np.array_equal(ds["counts"],counts):
            raise ValueError("label order mismatch")
        atomic_npz(folder/"targets.npz",engine=low[:,0],deep=high[:,0],ids=ids,games=selected["raw_game_index"].to_numpy())
        hashes["targets.npz"]=sha(folder/"targets.npz")
        dump(manifest,{"ids_sha256":digest(ids),"hashes":hashes,"rows":len(ids),
            "human_engine_agreement":float(np.mean(human==low[:,0])),
            "engine_deep_agreement":float(np.mean(low[:,0]==high[:,0])) if split=="test" else None,
            "mean_depth":float(low[:,2].mean())})
        del tasks,rows,selected,ds,old,low,high
        print("engine_data_ready",split,len(ids),flush=True)
    return meta

def initialize_worker(root,meta,threads):
    global ROOT,META,DATA
    ROOT=Path(root);META=meta
    torch.set_num_threads(threads);torch.set_num_interop_threads(1)
    DATA={}
    for split in ("train","val","test"):
        folder=ROOT/"data"/split
        d=unpack(folder)
        with np.load(folder/"targets.npz",allow_pickle=False) as z:
            d["engine"]=z["engine"];d["deep"]=z["deep"]
        DATA[split]=d

def initial(kind,seed):
    c=cfg()
    torch.manual_seed(seed)
    m=MAIA3Model(c)
    for name,p in m.named_parameters():
        p.requires_grad_(name.startswith(("transformer.","token_projection.","elo_embedding_","abs_pe.","gab_shared_weight")))
    torch.manual_seed(seed+100000)
    h=make_head(kind,c)
    # Common same-shaped parameters of action heads initialized identically.
    torch.manual_seed(seed+100000)
    common=make_head("CAH",c).state_dict()
    state=h.state_dict()
    h.load_state_dict({k:common[k].clone() if k in common and common[k].shape==v.shape else v for k,v in state.items()})
    return m,h

def encoder_digest(m):
    h=hashlib.sha256()
    for name,p in m.named_parameters():
        if p.requires_grad:
            h.update(name.encode());h.update(p.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()

def get_batch(ds,ix):
    x,own,opp,a,human=inputs(ds,ix)
    own.fill_(ELO);opp.fill_(ELO)
    y=torch.from_numpy(ds["engine"][ix].astype(np.int64))
    return x,own,opp,a,y

@torch.inference_mode()
def evaluate(m,h,split,include_rows=False):
    m.eval();h.eval();ds=DATA[split];values=[];choices=[]
    for lo in range(0,len(ds["labels"]),32):
        ix=np.arange(lo,min(lo+32,len(ds["labels"])))
        x,own,opp,a,y=get_batch(ds,ix)
        logits=score(h,board_features(m,x,own,opp),a).masked_fill(~a["action_mask"],-torch.inf)
        prob=logits.softmax(1);top=logits.topk(min(3,logits.shape[1]),dim=1).indices
        v=[]
        for t in (y,torch.from_numpy(ds["deep"][ix].astype(np.int64)),torch.from_numpy(ds["labels"][ix].astype(np.int64))):
            q=prob.gather(1,t[:,None]).squeeze(1)
            v.append(torch.stack((F.cross_entropy(logits,t,reduction="none"),top[:,0]==t,
                ((top==t[:,None])&a["action_mask"].gather(1,top)).any(1),prob.square().sum(1)-2*q+1,
                -(prob*prob.clamp_min(1e-30).log()).sum(1)),1))
        ar=torch.stack(v,1).cpu().numpy()
        if not np.isfinite(ar).all():raise ValueError("nonfinite metrics")
        values.append(ar);choices.append(top[:,0].cpu().numpy())
    ar=np.concatenate(values,axis=0);same=ds["engine"]==ds["deep"]
    def metrics(x):
        return {k:dict(zip(FIELDS,v.tolist())) for k,v in zip(("engine","deep_engine","human"),x.mean(0,dtype=np.float64))}
    report={"rows":len(ar),"targets":metrics(ar),"agreement_rows":int(same.sum()),
            "agreement_subset":metrics(ar[same]) if same.any() else None}
    return (report,ar,np.concatenate(choices)) if include_rows else report

def lr_at(t):
    warm=META["warmup"];steps=META["steps"];lr=META["lr"];minimum=META["minimum_lr"]
    if t<warm:return lr*(t+1)/warm
    f=(t-warm)/max(1,steps-warm-1)
    return minimum+(lr-minimum)*.5*(1+math.cos(math.pi*f))

def train(task):
    kind,seed=task
    folder=ROOT/"runs"/kind/f"seed-{seed}";folder.mkdir(parents=True,exist_ok=True)
    result_path=folder/"summary.json"
    if result_path.exists():
        r=read(result_path)
        if sha(Path(r["best_checkpoint"]))!=r["best_sha256"]:raise ValueError("best checkpoint changed")
        return r
    m,h=initial(kind,seed)
    initial_hash=encoder_digest(m)
    params=[p for p in m.parameters() if p.requires_grad]+list(h.parameters())
    opt=torch.optim.AdamW(params,lr=META["lr"],betas=(.9,.999),eps=1e-8,weight_decay=.01)
    schedule=torch.randint(len(DATA["train"]["labels"]),(META["steps"],META["batch_size"]),generator=torch.Generator().manual_seed(seed)).numpy()
    config_hash=sha(ROOT/"config.json");identity=[kind,seed,config_hash]
    resume=folder/"resume.pt";history=[];start=0;best=float("inf");beststep=None;bestpath=None
    loss_sum=0.;loss_n=0
    if resume.exists():
        state=torch.load(resume,weights_only=True,map_location="cpu")
        if state["identity"]!=identity or state["initial_encoder_sha256"]!=initial_hash:raise ValueError("resume identity mismatch")
        m.load_state_dict(state["encoder"]);h.load_state_dict(state["head"]);opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"]);start=state["step"];history=state["history"];best=state["best"];beststep=state["beststep"]
        loss_sum=state["loss_sum"];loss_n=state["loss_n"]
        bestpath=folder/f"best-{beststep:06d}.pt"
        if not bestpath.exists():raise ValueError("missing best snapshot")
    def snapshot(step):
        return {"identity":identity,"step":step,"encoder":m.state_dict(),"head":h.state_dict(),
            "initial_encoder_sha256":initial_hash}
    def record(step):
        nonlocal best,beststep,bestpath,loss_sum,loss_n
        val=evaluate(m,h,"val")
        v=val["targets"]["engine"]["nll"]
        history.append({"step":step,"validation":val,"training_loss":loss_sum/loss_n if loss_n else None})
        if v<best:
            best=v;beststep=step;bestpath=folder/f"best-{step:06d}.pt";save(bestpath,snapshot(step))
        loss_sum=0.;loss_n=0
        print("engine_scratch",kind,seed,step,val["targets"]["engine"],"best",beststep,flush=True)
    def persist(step):
        save(resume,{**snapshot(step),"optimizer":opt.state_dict(),"rng":torch.get_rng_state(),
            "history":history,"best":best,"beststep":beststep,"loss_sum":loss_sum,"loss_n":loss_n})
        for p in folder.glob("best-*.pt"):
            if p!=bestpath:p.unlink()
    if not history:record(0);persist(0)
    for t in range(start,META["steps"]):
        m.eval();h.train()
        for g in opt.param_groups:g["lr"]=lr_at(t)
        ix=schedule[t];x,own,opp,a,y=get_batch(DATA["train"],ix)
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(score(h,board_features(m,x,own,opp),a),y)
        if not torch.isfinite(loss):raise ValueError("nonfinite loss")
        loss.backward()
        if t==0:
            ep=[p for p in m.parameters() if p.requires_grad]
            if any(p.grad is None for p in ep) or not any(p.grad.abs().max().item()>0 for p in ep):
                raise ValueError("encoder gradient missing")
        torch.nn.utils.clip_grad_norm_(params,3.5,error_if_nonfinite=True);opt.step()
        loss_sum+=float(loss.detach());loss_n+=1
        step=t+1
        if step in META["checkpoints"]:record(step)
        if step in META["checkpoints"] or step%250==0:persist(step)
    if encoder_digest(m)==initial_hash:raise ValueError("encoder did not learn")
    # Test exactly once after fixed training budget; no test-based selection.
    final,fr,fp=evaluate(m,h,"test",include_rows=True)
    state=torch.load(bestpath,weights_only=True,map_location="cpu")
    m.load_state_dict(state["encoder"]);h.load_state_dict(state["head"])
    selected,sr,sp=evaluate(m,h,"test",include_rows=True)
    atomic_npz(folder/"test_metrics.npz",selected=sr,final=fr,selected_action=sp,final_action=fp)
    result={"architecture":kind,"seed":seed,"initial_encoder_sha256":initial_hash,
        "trainable_encoder_parameters":sum(p.numel() for p in m.parameters() if p.requires_grad),
        "head_parameters":sum(p.numel() for p in h.parameters()),"steps":META["steps"],
        "history":history,"best_step":beststep,"best_validation_nll":best,
        "convergence_diagnostic":{"last_validation_nll":history[-1]["validation"]["targets"]["engine"]["nll"],
          "last_minus_best":history[-1]["validation"]["targets"]["engine"]["nll"]-best,
          "best_at_last_checkpoint":beststep==META["steps"],
          "last_two_validation_delta":history[-1]["validation"]["targets"]["engine"]["nll"]-history[-2]["validation"]["targets"]["engine"]["nll"]},
        "best_checkpoint":str(bestpath),"best_sha256":sha(bestpath),"selected_test":selected,"final_test":final,
        "test_metrics":str(folder/"test_metrics.npz"),"test_metrics_sha256":sha(folder/"test_metrics.npz")}
    dump(result_path,result);return result

def aggregate(results,root):
    with np.load(root/"data"/"test"/"targets.npz",allow_pickle=False) as z:
        games=z["games"]
    _,gi=np.unique(games,return_inverse=True);ng=int(gi.max()+1);den=np.bincount(gi)
    by={};summary={}
    for k in KINDS:
        rr=sorted([r for r in results if r["architecture"]==k],key=lambda r:r["seed"])
        rows=[]
        for r in rr:
            p=Path(r["test_metrics"])
            if sha(p)!=r["test_metrics_sha256"]:raise ValueError("test data changed")
            with np.load(p,allow_pickle=False) as z:rows.append(z["selected"][:,:2,:].astype(np.float64))
        by[k]=np.stack(rows)
        summary[k]={target:dict(zip(FIELDS,v.tolist())) for target,v in zip(("engine","deep_engine"),by[k].mean((0,1)))}
    def contrast(delta):
        d=delta.mean(0).reshape(len(gi),-1)
        num=np.stack([np.bincount(gi,weights=d[:,i]) for i in range(d.shape[1])],1)
        rng=np.random.default_rng(SEED+1);samples=[]
        for _ in range(16):
            w=rng.multinomial(ng,np.full(ng,1/ng),size=64);samples.append((w@num)/(w@den)[:,None])
        ci=np.quantile(np.concatenate(samples),[.025,.975],axis=0)
        return {target:{k:{"delta":float(d[:,j*len(FIELDS)+i].mean()),
                     "ci95":ci[:,j*len(FIELDS)+i].tolist()} for i,k in enumerate(FIELDS)} for j,target in enumerate(("engine","deep_engine"))}
    return {"means":summary,"CAH_minus_controls":{k:contrast(by["CAH"]-v) for k,v in by.items() if k!="CAH"},
        "games":ng,"bootstrap":"1024 paired game cluster replicates, conditional on fixed seeds, nominal intervals"}


def quality_init(path,nodes):
    global QUALITY_ENGINE,QUALITY_NODES
    QUALITY_ENGINE=engine_setup(path);QUALITY_NODES=nodes
    Finalize(None,QUALITY_ENGINE.quit,exitpriority=10)

def quality_position(task):
    i,prefix,uci,indices=task
    board=chess.Board()
    for move in prefix:board.push_uci(move)
    legal=[chess.Move.from_uci(u) for u in uci]
    if set(legal)!=set(board.legal_moves):raise ValueError("quality root mismatch")
    values=[]
    for j in indices:
        move=legal[j]
        info=QUALITY_ENGINE.analyse(board,chess.engine.Limit(nodes=QUALITY_NODES),
            root_moves=[move],game=object(),info=chess.engine.INFO_ALL)
        if not info.get("pv") or info["pv"][0]!=move or "score" not in info:
            raise ValueError("forced-root evaluation failed")
        value=info["score"].pov(board.turn)
        values.append(value.wdl(model="sf",ply=board.ply()).expectation())
    if not np.isfinite(values).all() or min(values)<0 or max(values)>1:raise ValueError("invalid quality scores")
    return i,np.asarray(values,np.float64)

def quality_evaluation(args,root,hf,meta,results):
    folder=root/"quality";folder.mkdir(exist_ok=True)
    with np.load(root/"data"/"test"/"targets.npz",allow_pickle=False) as z:
        all_ids=z["ids"];deep=z["deep"];games=z["games"]
    ix=np.sort(np.random.default_rng(SEED+2).choice(len(all_ids),meta["quality_rows"],replace=False))
    ids=all_ids[ix];reference=deep[ix]
    records=sorted(results,key=lambda r:(r["architecture"],r["seed"]))
    preds=[]
    for r in records:
        path=Path(r["test_metrics"])
        if sha(path)!=r["test_metrics_sha256"]:raise ValueError("quality predictions changed")
        with np.load(path,allow_pickle=False) as z:preds.append(z["selected_action"][ix].astype(np.int64))
    preds=np.stack(preds,axis=1)
    config={"test_ids_sha256":digest(ids),"predictions_sha256":digest(preds),
        "references_sha256":digest(reference),"records":[{"architecture":r["architecture"],"seed":r["seed"],
            "checkpoint_sha256":r["best_sha256"]} for r in records],"nodes":meta["quality_nodes"],"engine":meta["engine"]}
    cp=folder/"config.json"
    if cp.exists() and read(cp)!=config:raise ValueError("quality config mismatch")
    dump(cp,config)
    audit=read(hf/"distribution_audit.json");rawinfo=read(hf/"allie_raw_schema.json")
    al=pq.read_table(hf/"allie_history_alignment.parquet",columns=["row_index","matches","raw_game_index","game_id","ply","oldest_board"])
    selected=al.take(pa.array(ids))
    rows=read_rows(Path(audit["inputs"]["allie"]["path"]),ids)
    tasks,_,counts,_=replay_tasks(Path(rawinfo["path"]),rows,selected)
    candidate=np.concatenate((preds,reference[:,None]),axis=1)
    if (candidate<0).any() or (candidate>=counts[:,None]).any():raise ValueError("illegal predicted action")
    choices=[np.unique(row).tolist() for row in candidate]
    tasklist=[(*t,cc) for t,cc in zip(tasks,choices)]
    points=np.empty(candidate.shape,np.float64)
    def consume(lo,hi,path):
        with np.load(path,allow_pickle=False) as z:
            if not np.array_equal(z["ids"],ids[lo:hi]) or z["points"].shape!=(hi-lo,candidate.shape[1]):
                raise ValueError("quality chunk mismatch")
            points[lo:hi]=z["points"]
    engine=Path(meta["engine"]["binary"])
    if engine_identity(engine)!=meta["engine"]:raise ValueError("engine changed")
    missing=[]
    for lo in range(0,len(ids),32):
        hi=min(lo+32,len(ids));path=folder/f"points-{lo:06d}.npz"
        if path.exists():consume(lo,hi,path)
        else:missing.append((lo,hi,path))
    if missing:
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context("spawn"),
                initializer=quality_init,initargs=(str(engine),meta["quality_nodes"])) as pool:
            for lo,hi,path in missing:
                out=[]
                for k,(i,values) in enumerate(pool.map(quality_position,tasklist[lo:hi],chunksize=1)):
                    if i!=lo+k:raise ValueError("quality task order")
                    mapping=dict(zip(choices[i],values))
                    out.append([mapping[j] for j in candidate[i]])
                atomic_npz(path,ids=ids[lo:hi],points=np.asarray(out))
                consume(lo,hi,path)
                print("engine_quality",hi,"/",len(ids),flush=True)
    if not np.isfinite(points).all() or (points<0).any() or (points>1).any():raise ValueError("invalid quality cache")
    gap=points[:,-1,None]-points[:,:-1]
    regret=points.max(1,keepdims=True)-points[:,:-1]
    metrics=np.stack((regret,gap,regret<=.01,regret<=.05),axis=2)
    _,gi=np.unique(games[ix],return_inverse=True);ng=int(gi.max()+1);den=np.bincount(gi)
    by={};means={};per_seed=[]
    for j,r in enumerate(records):
        per_seed.append({"architecture":r["architecture"],"seed":r["seed"],
            **dict(zip(QUALITY_FIELDS,metrics[:,j].mean(0).tolist()))})
    for k in KINDS:
        cols=[j for j,r in enumerate(records) if r["architecture"]==k]
        by[k]=metrics[:,cols].mean(1);means[k]=dict(zip(QUALITY_FIELDS,by[k].mean(0).tolist()))
    contrasts={}
    for k in KINDS:
        if k=="CAH":continue
        d=by["CAH"]-by[k];num=np.stack([np.bincount(gi,weights=d[:,i]) for i in range(d.shape[1])],1)
        rng=np.random.default_rng(SEED+3);draw=[]
        for _ in range(16):
            w=rng.multinomial(ng,np.full(ng,1/ng),size=64);draw.append((w@num)/(w@den)[:,None])
        ci=np.quantile(np.concatenate(draw),[.025,.975],axis=0)
        contrasts[k]={name:{"delta":float(d[:,j].mean()),"ci95":ci[:,j].tolist()} for j,name in enumerate(QUALITY_FIELDS)}
    atomic_npz(folder/"quality_metrics.npz",ids=ids,games=games[ix],predictions=preds,deep_reference=reference,points=points,metrics=metrics)
    report={"config":config,"rows":len(ids),"games":ng,"distinct_root_evaluations":sum(len(c) for c in choices),
        "means":means,"per_seed":per_seed,"CAH_minus_controls":contrasts,
        "wdl_regret":"max expected score among common evaluated candidates minus model argmax expected score",
        "reference_gap":"forced-root expected score of deeper PV move minus model argmax score; may be negative",
        "within_001":"fraction within 0.01 WDL expected-score regret","within_005":"fraction within 0.05",
        "bootstrap":"1024 paired game-cluster replicates; conditional on fixed three seeds; nominal intervals",
        "limitations":"Restricted candidate set, not all legal actions; finite forced-root Stockfish search; WDL not human win probability."}
    dump(folder/"summary.json",report)
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",default="results/human-fidelity");p.add_argument("--run-dir")
    p.add_argument("--stockfish");p.add_argument("--workers",type=int,default=4)
    p.add_argument("--threads-per-worker",type=int,default=1)
    p.add_argument("--train-rows",type=int,default=50000);p.add_argument("--val-rows",type=int,default=5000)
    p.add_argument("--test-rows",type=int,default=5000);p.add_argument("--steps",type=int,default=50000)
    p.add_argument("--batch-size",type=int,default=32);p.add_argument("--lr",type=float,default=3e-4)
    p.add_argument("--nodes",type=int,default=8000);p.add_argument("--deep-nodes",type=int,default=32000)
    p.add_argument("--prepare-only",action="store_true");args=p.parse_args()
    if min(args.train_rows,args.val_rows,args.test_rows,args.steps,args.batch_size,args.workers,args.threads_per_worker)<1 or not 0<args.lr or not 0<args.nodes<args.deep_nodes:p.error("invalid budget")
    torch.set_num_threads(args.threads_per_worker);torch.set_num_interop_threads(1)
    hf=Path(args.output).resolve();root=Path(args.run_dir).resolve() if args.run_dir else hf/"engine_scratch_final_v2"
    root.mkdir(parents=True,exist_ok=True);meta=prepare(args,root,hf)
    if args.prepare_only:return
    tasks=[(k,s) for s in SEEDS for k in KINDS]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context("spawn"),
        initializer=initialize_worker,initargs=(str(root),meta,args.threads_per_worker)) as pool:
        futures=[pool.submit(train,t) for t in tasks];results=[f.result() for f in as_completed(futures)]
    for seed in SEEDS:
        if len({r["initial_encoder_sha256"] for r in results if r["seed"]==seed})!=1:raise ValueError("encoder initialization not shared")
    quality=quality_evaluation(args,root,hf,meta,results)
    report={"config":meta,"runs":results,"aggregate":aggregate(results,root),"move_quality":quality,
        "annotations":{k:read(root/"data"/k/"manifest.json") for k in ("train","val","test")},
        "limitations":["No human training or pretrained checkpoint; policy-only objective; constant Elo.",
        "Game-disjoint splits from historical ALLIE games, not independent unique board states; repeated positions can cross games.",
        "Top PV at finite node budget, not a proven optimal action; higher-budget reference is also approximate.",
        "Equal architecture training steps, shared LR schedule, not exhaustive optimization or proof of convergence.",
        "Human-match metrics are diagnostics only, not trained human-control comparison.",
        "SAH and CAH-attention-only excluded before engine results; no claim of inferiority on engine objective.",
        "Regret is relative to common evaluated candidate moves, not exhaustive optimality."]}
    dump(root/"summary.json",report)
    dump(hf/"engine_scratch_final_summary.json",report)
    print("completed",hf/"engine_scratch_final_summary.json",flush=True)
if __name__=="__main__":main()

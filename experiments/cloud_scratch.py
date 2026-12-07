"""Portable cloud campaign: export verified local data, train one paired run,
diagnose retained checkpoints, aggregate. Does not modify local experiment files.
"""
import argparse, hashlib, json, math, os, shutil, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import numpy as np
import torch
import torch.nn.functional as F
import pyarrow as pa
import pyarrow.parquet as pq
from experiments import engine_from_scratch as e, human_from_scratch as h, scratch_mechanisms as mech
from experiments.allie_error import replay_tasks, engine_identity
from experiments.allie_behavior import read_rows

SCHEDULE=(0,500,1000,2000,4000,8000,12000,16000,20000,30000,40000,50000)
KINDS=e.KINDS
SEEDS=e.SEEDS
ROOT=Path("cloud-study")
INPUT=ROOT/"input"
META=None

def export_data(source,dest):
    hf=Path(source).expanduser().resolve()
    local=hf/"engine_scratch_final_v2"
    meta,manifests=h.verify_data(local)
    if meta["sizes"]!={"train":50000,"val":5000,"test":5000} or meta["batch_size"]!=32 or meta["steps"]!=50000:
        raise ValueError("unexpected local experiment budget")
    dest.mkdir(parents=True,exist_ok=True)
    for split in ("train","val","test"):
        src=local/"data"/split;out=dest/"data"/split;out.mkdir(parents=True,exist_ok=True)
        manifest=e.read(src/"manifest.json")
        for name in [*manifest["hashes"],"manifest.json"]:
            shutil.copy2(src/name,out/name)
    mech.prepare(hf,local,dest,meta,1000)
    with np.load(local/"data"/"test"/"targets.npz",allow_pickle=False) as z:
        allids=z["ids"];games=z["games"];deep=z["deep"]
    ix=np.sort(np.random.default_rng(e.SEED+2).choice(len(allids),meta["quality_rows"],replace=False))
    ids=allids[ix]
    audit=e.read(hf/"distribution_audit.json");raw=e.read(hf/"allie_raw_schema.json")
    al=pq.read_table(hf/"allie_history_alignment.parquet",columns=["row_index","matches","raw_game_index","game_id","ply","oldest_board"])
    tasks,labels,counts,_=replay_tasks(Path(raw["path"]),read_rows(Path(audit["inputs"]["allie"]["path"]),ids),al.take(pa.array(ids)))
    e.dump(dest/"quality_tasks.json",{"ix":ix.tolist(),"ids":ids.tolist(),"games":games[ix].tolist(),"reference":deep[ix].tolist(),"tasks":tasks,"counts":counts.tolist()})
    # Paths from the local machine are not needed by hosted training jobs.
    config={"protocol":"cloud_adaptive_paired_v1","source_config_sha256":e.sha(local/"config.json"),
        "source_manifests":manifests,"sizes":meta["sizes"],"architectures":list(KINDS),"seeds":list(SEEDS),
        "model_config":meta["model_config"],"batch_size":32,"steps":50000,"warmup":500,"lr":3e-4,"minimum_lr":3e-5,
        "min_steps":8000,"patience_steps":6000,"min_delta":.001,
        "checkpoints":[0,500,1000,*range(2000,50001,2000)],"representation_steps":list(SCHEDULE),
        "stage_boundaries":[24000,50000],"elo_inputs":[e.ELO,e.ELO],
        "engine":{k:v for k,v in meta["engine"].items() if k!="binary"},
        "quality_nodes":meta["quality_nodes"],"quality_rows":meta["quality_rows"],
        "allie_sha256":meta["allie_sha256"],"raw_sha256":meta["raw_sha256"],"alignment_sha256":meta["alignment_sha256"]}
    config["payload_sha256"]={str(p.relative_to(dest)):e.sha(p) for p in sorted(dest.rglob("*")) if p.is_file() and p.name!="config.json"}
    e.dump(dest/"config.json",config)
    print("portable dataset ready",dest,flush=True)

def verify_input():
    meta=e.read(INPUT/"config.json")
    if meta["protocol"]!="cloud_adaptive_paired_v1" or meta["architectures"]!=list(KINDS) or meta["seeds"]!=list(SEEDS):
        raise ValueError("portable config mismatch")
    if json.loads(json.dumps(vars(e.cfg())))!=meta["model_config"]:raise ValueError("model config mismatch")
    for p,d in meta["payload_sha256"].items():
        if e.sha(INPUT/p)!=d:raise ValueError("portable data changed: "+p)
    return meta

def run_folder(arm,kind,seed):return ROOT/arm/"runs"/kind/f"seed-{seed}"

def train(args):
    meta=verify_input()
    if str(torch.__version__)!="2.15.0+cpu":raise ValueError("unexpected hosted torch version")
    e.initialize_worker(INPUT,meta,args.threads)
    arm,kind,seed=args.arm,args.architecture,args.seed
    folder=run_folder(arm,kind,seed);folder.mkdir(parents=True,exist_ok=True)
    trajectory=folder/"trajectory";trajectory.mkdir(exist_ok=True)
    config={"arm":arm,"architecture":kind,"seed":seed,"input_config_sha256":e.sha(INPUT/"config.json"),
            "script_sha256":e.sha(__file__),"torch":str(torch.__version__),"threads":args.threads}
    cp=folder/"config.json"
    if cp.exists() and e.read(cp)!=config:raise ValueError("resume config changed")
    e.dump(cp,config)
    identity=[kind,seed,e.sha(cp)]
    m,head=e.initial(kind,seed)
    initial=e.encoder_digest(m)
    hh=hashlib.sha256()
    for name,v in head.state_dict().items():
        hh.update(name.encode());hh.update(v.detach().contiguous().cpu().numpy().tobytes())
    initial_head=hh.hexdigest()
    params=[p for p in m.parameters() if p.requires_grad]+list(head.parameters())
    opt=torch.optim.AdamW(params,lr=meta["lr"],betas=(.9,.999),eps=1e-8,weight_decay=.01)
    schedule=torch.randint(meta["sizes"]["train"],(meta["steps"],meta["batch_size"]),generator=torch.Generator().manual_seed(seed)).numpy()
    resume=folder/"resume.pt";bestpath=folder/"best.pt"
    step=0;history=[];best=float("inf");beststep=0;anchor=float("inf");anchorstep=0;stopped=False;loss_sum=0.;loss_n=0
    if resume.exists():
        st=torch.load(resume,weights_only=True,map_location="cpu")
        if st["identity"]!=identity or st["initial_encoder_sha256"]!=initial or st["initial_head_sha256"]!=initial_head:
            raise ValueError("resume identity mismatch")
        m.load_state_dict(st["encoder"]);head.load_state_dict(st["head"]);opt.load_state_dict(st["optimizer"])
        torch.set_rng_state(st["rng"]);step=st["step"];history=st["history"];best=st["best"];beststep=st["beststep"]
        anchor=st["anchor"];anchorstep=st["anchorstep"];stopped=st["stopped"];loss_sum=st["loss_sum"];loss_n=st["loss_n"]
        bestpath=folder/f"best-{beststep:06d}.pt"
        if not bestpath.exists():raise ValueError("missing selected checkpoint")
    elif args.stage!=1:raise ValueError("stage 1 checkpoint missing")
    def snapshot():
        return {"identity":identity,"step":step,"encoder":m.state_dict(),"head":head.state_dict(),
                "initial_encoder_sha256":initial,"initial_head_sha256":initial_head}
    def record():
        nonlocal best,beststep,bestpath,anchor,anchorstep,stopped,loss_sum,loss_n
        val=e.evaluate(m,head,"val")
        value=val["targets"][arm]["nll"]
        history.append({"step":step,"validation":val,"training_loss":loss_sum/loss_n if loss_n else None})
        if value<best:
            best=value;beststep=step;bestpath=folder/f"best-{step:06d}.pt";e.save(bestpath,snapshot())
        if value<anchor-meta["min_delta"]:
            anchor=value;anchorstep=step
        if step>=meta["min_steps"] and step-anchorstep>=meta["patience_steps"]:stopped=True
        if step in meta["representation_steps"] or stopped or step==meta["steps"]:
            e.save(trajectory/f"step-{step:06d}.pt",snapshot())
        loss_sum=0.;loss_n=0
        print("cloud_scratch",arm,kind,seed,step,val["targets"][arm],"best",beststep,"stop",stopped,flush=True)
    def persist():
        e.save(resume,{**snapshot(),"optimizer":opt.state_dict(),"rng":torch.get_rng_state(),
            "history":history,"best":best,"beststep":beststep,"anchor":anchor,"anchorstep":anchorstep,
            "stopped":stopped,"loss_sum":loss_sum,"loss_n":loss_n})
        for p in folder.glob("best-*.pt"):
            if p!=bestpath:p.unlink()
    if not history:record();persist()
    limit=meta["stage_boundaries"][args.stage-1]
    if step>limit:raise ValueError("resume exceeds stage limit")
    while step<limit and not stopped:
        t=step;m.eval();head.train()
        for g in opt.param_groups:g["lr"]=e.lr_at(t)
        ix=schedule[t];ds=e.DATA["train"]
        x,own,opp,a,y=e.get_batch(ds,ix)
        if arm=="human":y=torch.from_numpy(ds["labels"][ix].astype(np.int64))
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(e.score(head,e.board_features(m,x,own,opp),a),y)
        if not torch.isfinite(loss):raise ValueError("nonfinite loss")
        loss.backward()
        if t==0:
            ep=[p for p in m.parameters() if p.requires_grad]
            if any(p.grad is None for p in ep) or not any(p.grad.abs().max().item()>0 for p in ep):raise ValueError("encoder gradient missing")
        torch.nn.utils.clip_grad_norm_(params,3.5,error_if_nonfinite=True);opt.step()
        loss_sum+=float(loss.detach());loss_n+=1;step+=1
        if step in meta["checkpoints"]:record()
        if step in meta["checkpoints"] or step%250==0 or step==limit or stopped:persist()
    if args.stage==1:
        print("stage 1 complete",step,flush=True);return
    if not stopped and step!=meta["steps"]:raise ValueError("incomplete training")
    if e.encoder_digest(m)==initial:raise ValueError("encoder did not learn")
    # Test only after stopping is determined. Report common 8k budget in addition to selected/final.
    final,fr,fp=e.evaluate(m,head,"test",True)
    state=torch.load(bestpath,weights_only=True,map_location="cpu")
    m.load_state_dict(state["encoder"]);head.load_state_dict(state["head"])
    selected,sr,sp=e.evaluate(m,head,"test",True)
    fixed=torch.load(trajectory/"step-008000.pt",weights_only=True,map_location="cpu")
    m.load_state_dict(fixed["encoder"]);head.load_state_dict(fixed["head"])
    common,cr,cpred=e.evaluate(m,head,"test",True)
    e.atomic_npz(folder/"test_metrics.npz",selected=sr,final=fr,common=cr,selected_action=sp,final_action=fp,common_action=cpred)
    result={"arm":arm,"architecture":kind,"seed":seed,"initial_encoder_sha256":initial,"initial_head_sha256":initial_head,
       "trainable_encoder_parameters":sum(p.numel() for p in m.parameters() if p.requires_grad),"head_parameters":sum(p.numel() for p in head.parameters()),
       "steps":step,"history":history,"best_step":beststep,"best_validation_nll":best,
       "stop_reason":"patience" if stopped else "maximum_steps","significant_improvement_step":anchorstep,
       "best_checkpoint":str(bestpath),"best_sha256":e.sha(bestpath),"selected_test":selected,"final_test":final,"common_8000_test":common,
       "trajectory":[{"step":int(p.stem.split("-")[-1]),"path":str(p),"sha256":e.sha(p)} for p in sorted(trajectory.glob("step-*.pt"))],
       "test_metrics":str(folder/"test_metrics.npz"),"test_metrics_sha256":e.sha(folder/"test_metrics.npz")}
    e.dump(folder/"summary.json",result)
    print("run complete",arm,kind,seed,step,flush=True)

def diagnose(args):
    meta=verify_input()
    folder=run_folder(args.arm,args.architecture,args.seed)
    r=e.read(folder/"summary.json")
    if r["arm"]!=args.arm or r["architecture"]!=args.architecture or r["seed"]!=args.seed:raise ValueError("run mismatch")
    out=ROOT/"diagnostics";out.mkdir(parents=True,exist_ok=True)
    shutil.copy2(INPUT/"probe.npz",out/"probe.npz")
    tasks,coverage=mech.tasks_for(args.arm,ROOT/args.arm,{"runs":[r]},meta)
    coverage[0]["not_reached_steps"]=[s for s in meta["representation_steps"] if s>r["steps"]]
    coverage[0]["missing_steps"]=[s for s in meta["representation_steps"] if s<=r["steps"] and s not in coverage[0]["available_steps"]]
    if coverage[0]["missing_steps"]:raise ValueError("missing scheduled representation snapshots")
    # The final step, selected step and predefined snapshots (not every 2k validation point).
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context("spawn"),
            initializer=mech.init_worker,initargs=(str(INPUT),str(out),meta,args.threads)) as pool:
        results=[f.result() for f in as_completed([pool.submit(mech.analyze,t) for t in tasks])]
    compact=ROOT/"compact"/args.arm/args.architecture/str(args.seed)
    compact.mkdir(parents=True,exist_ok=True)
    for row in results:
        p=Path(row["cka_samples"]);d=compact/f"cka-{row['step']:06d}.npz"
        shutil.copy2(p,d);row["cka_samples"]=str(d);row["cka_samples_sha256"]=e.sha(d)
    # Retain result + per-position test metrics, not optimizer/weights in final compact artifact.
    p=compact/"test_metrics.npz";shutil.copy2(r["test_metrics"],p);r["test_metrics"]=str(p)
    e.dump(compact/"result.json",{"run":r,"coverage":coverage[0],"diagnostics":results})
    print("diagnostics complete",args.arm,args.architecture,args.seed,flush=True)

def collect_adaptive(runs,meta):
    expected={(k,s) for k in KINDS for s in SEEDS}
    if len(runs)!=len(expected) or {(r["architecture"],r["seed"]) for r in runs}!=expected:raise ValueError("incomplete runs")
    result={}
    for r in runs:
        step=r["steps"]
        if step< meta["min_steps"] or step>meta["steps"] or [x["step"] for x in r["history"]]!=[s for s in meta["checkpoints"] if s<=step]:
            raise ValueError("adaptive history mismatch")
        p=Path(r["test_metrics"])
        if e.sha(p)!=r["test_metrics_sha256"]:raise ValueError("test metrics mismatch")
        with np.load(p,allow_pickle=False) as z:
            a=z["selected"].astype(np.float64);f=z["final"].astype(np.float64);c=z["common"].astype(np.float64)
        for name,v in (("selected_test",a),("final_test",f),("common_8000_test",c)):
            if v.shape!=(meta["sizes"]["test"],3,len(e.FIELDS)) or not np.isfinite(v).all():raise ValueError("invalid metrics")
            for j,t in enumerate(("engine","deep_engine","human")):
                np.testing.assert_allclose(v[:,j].mean(0),[r[name]["targets"][t][key] for key in e.FIELDS],rtol=1e-8,atol=1e-10)
        result[r["architecture"],r["seed"]]=(r,a,f)
    return result

def load_compact(incoming):
    runs={a:[] for a in ("engine","human")};coverage=[];diagnostics=[]
    for arm in runs:
        for k in KINDS:
            for s in SEEDS:
                src=Path(incoming)/f"compact-{arm}-{k}-{s}"
                dest=ROOT/"compact"/arm/k/str(s);dest.mkdir(parents=True,exist_ok=True)
                for p in src.iterdir():shutil.copy2(p,dest/p.name)
                r=e.read(dest/"result.json")
                if (r["run"]["arm"],r["run"]["architecture"],r["run"]["seed"])!=(arm,k,s):raise ValueError("artifact identity mismatch")
                runs[arm].append(r["run"]);coverage.append(r["coverage"]);diagnostics.extend(r["diagnostics"])
                for d in r["diagnostics"]:
                    if e.sha(d["cka_samples"])!=d["cka_samples_sha256"]:raise ValueError("CKA sample changed")
    return runs,coverage,diagnostics

def aggregate(args):
    meta=verify_input();runs,coverage,diagnostics=load_compact(args.incoming)
    # Original paired interaction implementation, with explicit adaptive-budget validation.
    h.collect=collect_adaptive
    for arm in runs:
        out=ROOT/arm;out.mkdir(exist_ok=True)
        e.dump(out/"config.json",{"protocol":meta["protocol"],"target":arm,"input_config_sha256":e.sha(INPUT/"config.json")})
        e.dump(out/"summary.json",{"config":meta,"runs":runs[arm]})
    for a,b in zip(runs["engine"],runs["human"]):
        if a["initial_head_sha256"]!=b["initial_head_sha256"]:raise ValueError("initial head mismatch")
    report=h.paired_report(INPUT,ROOT/"human",meta,runs["engine"],runs["human"])
    report["common_8000_test_means"]={arm:{k:{t:{f:float(np.mean([r["common_8000_test"]["targets"][t][f] for r in rr if r["architecture"]==k])) for f in e.FIELDS} for t in ("engine","deep_engine","human")} for k in KINDS} for arm,rr in runs.items()}
    report["adaptive_budget"]={arm:[{"architecture":r["architecture"],"seed":r["seed"],"steps":r["steps"],"selected_step":r["best_step"],"stop_reason":r["stop_reason"]} for r in rr] for arm,rr in runs.items()}
    report["limitations"].append("Adaptive stopping with common 50k cosine horizon; selected/final budgets may differ. A fixed 8k test comparison is provided. Not proof of convergence.")
    # Reuse paired bootstrap for common-step comparison (same game rows, seeds).
    original=h.collect
    def common_collect(rr,mm):
        result=original(rr,mm)
        for key,(r,a,f) in result.items():
            with np.load(r["test_metrics"],allow_pickle=False) as z:
                result[key]=(r,z["common"].astype(np.float64),f)
        return result
    h.collect=common_collect
    report["common_8000_interactions"]=h.paired_report(INPUT,ROOT/"human",meta,runs["engine"],runs["human"])["interactions"]
    h.collect=original
    traj,cross=mech.compare_cka(diagnostics,coverage)
    e.dump(ROOT/"scratch_mechanisms_summary.json",{"config":meta,"coverage":coverage,"checkpoints":diagnostics,"cka_trajectories":traj,"cross_cka":cross,
        "limitations":["Only predefined representation snapshots and selected/final weights; other evaluation steps need not have saved weights.",
            "Gradient flow is fixed validation-batch gradients, not historical online gradients. Validation diagnostics are not independent test evidence."]})
    e.dump(ROOT/"matched_objective_summary.json",report)
    print("paired analyses complete",flush=True)


def quality(args):
    meta=verify_input();runs,_,_=load_compact(args.incoming)
    local=Path(args.source).expanduser().resolve()/"engine_scratch_final_v2"
    original=e.read(local/"config.json")
    if e.sha(local/"config.json")!=meta["source_config_sha256"]:raise ValueError("local source config changed")
    binary=Path(original["engine"]["binary"])
    ident=engine_identity(binary)
    if {k:v for k,v in ident.items() if k!="binary"}!=meta["engine"]:raise ValueError("Stockfish identity mismatch")
    q=e.read(INPUT/"quality_tasks.json")
    ix=np.asarray(q["ix"],np.int64);ref=np.asarray(q["reference"],np.int64)
    games=np.asarray(q["games"]);counts=np.asarray(q["counts"])
    records=[(arm,r) for arm,rr in runs.items() for r in rr]
    predictions=[]
    for arm,r in records:
        with np.load(r["test_metrics"],allow_pickle=False) as z:predictions.append(z["selected_action"][ix].astype(np.int64))
    pred=np.stack(predictions,1);candidate=np.concatenate((pred,ref[:,None]),1)
    if (candidate<0).any() or (candidate>=counts[:,None]).any():raise ValueError("illegal predicted move")
    folder=ROOT/"joint_quality";folder.mkdir(exist_ok=True)
    config={"input_sha256":e.sha(INPUT/"config.json"),"candidates_sha256":e.digest(candidate),
            "nodes":meta["quality_nodes"],"records":[[a,r["architecture"],r["seed"],r["best_sha256"]] for a,r in records]}
    cp=folder/"config.json"
    if cp.exists() and e.read(cp)!=config:raise ValueError("quality config changed")
    e.dump(cp,config)
    choices=[np.unique(row).tolist() for row in candidate]
    tasks=[(*t,c) for t,c in zip(q["tasks"],choices)]
    points=np.empty(candidate.shape,np.float64)
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context("spawn"),initializer=e.quality_init,
            initargs=(str(binary),meta["quality_nodes"])) as pool:
        for lo in range(0,len(ix),32):
            hi=min(lo+32,len(ix));p=folder/f"points-{lo:06d}.npz"
            if not p.exists():
                vals=[]
                for j,(i,v) in enumerate(pool.map(e.quality_position,tasks[lo:hi],chunksize=1)):
                    if i!=lo+j:raise ValueError("quality order mismatch")
                    scores=dict(zip(choices[i],v));vals.append([scores[x] for x in candidate[i]])
                e.atomic_npz(p,ids=np.asarray(q["ids"])[lo:hi],points=np.asarray(vals))
            with np.load(p,allow_pickle=False) as z:
                if not np.array_equal(z["ids"],np.asarray(q["ids"])[lo:hi]) or z["points"].shape!=(hi-lo,candidate.shape[1]):raise ValueError("quality cache mismatch")
                points[lo:hi]=z["points"]
            print("cloud_quality",hi,"/",len(ix),flush=True)
    if not np.isfinite(points).all() or (points<0).any() or (points>1).any():raise ValueError("invalid quality scores")
    regret=points.max(1,keepdims=True)-points[:,:-1];gap=points[:,-1,None]-points[:,:-1]
    metrics=np.stack((regret,gap,regret<=.01,regret<=.05),2)
    fields=e.QUALITY_FIELDS;by={};means={}
    per_seed=[{"arm":arm,"architecture":r["architecture"],"seed":r["seed"],**dict(zip(fields,metrics[:,j].mean(0).tolist()))} for j,(arm,r) in enumerate(records)]
    for arm in runs:
        by[arm]={};means[arm]={}
        for k in KINDS:
            cols=[j for j,(a,r) in enumerate(records) if a==arm and r["architecture"]==k]
            by[arm][k]=metrics[:,cols,:].transpose(1,0,2)
            means[arm][k]=dict(zip(fields,by[arm][k].mean((0,1)).tolist()))
    _,gi=np.unique(games,return_inverse=True);ng=int(gi.max()+1);den=np.bincount(gi)
    def ci(d):
        v=d.mean(0);num=np.stack([np.bincount(gi,weights=v[:,i]) for i in range(len(fields))],1)
        rng=np.random.default_rng(e.SEED+42);draw=[]
        for _ in range(16):
            w=rng.multinomial(ng,np.full(ng,1/ng),size=64);draw.append((w@num)/(w@den)[:,None])
        b=np.quantile(np.concatenate(draw),[.025,.975],axis=0)
        return {k:{"delta":float(v[:,j].mean()),"ci95":b[:,j].tolist(),"seed_deltas":d[:,:,j].mean(1).tolist()} for j,k in enumerate(fields)}
    comparisons={}
    for k in KINDS:
        if k=="CAH":continue
        en=by["engine"]["CAH"]-by["engine"][k];hu=by["human"]["CAH"]-by["human"][k]
        comparisons[k]={"engine_CAH_minus_control":ci(en),"human_CAH_minus_control":ci(hu),"interaction":ci(en-hu)}
    e.atomic_npz(folder/"metrics.npz",ids=np.asarray(q["ids"]),games=games,predictions=pred,reference=ref,points=points,metrics=metrics)
    report={"config":config,"rows":len(ix),"games":ng,"means":means,"per_seed":per_seed,"CAH_minus_controls":comparisons,
        "distinct_root_evaluations":sum(map(len,choices)),
        "reference":"Union of 24 validation-selected argmax moves and deeper PV; exact original Stockfish binary, common forced-root budget.",
        "limitations":"Finite candidate set, not exhaustive optimality. WDL quality is not human imitation.",
        "bootstrap":"1024 game-cluster replicates, conditional on three fixed seeds."}
    e.dump(ROOT/"joint_move_quality_summary.json",report)
    p=ROOT/"matched_objective_summary.json"
    if p.exists():
        combined=e.read(p);combined["joint_move_quality"]=report;e.dump(p,combined)

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="cmd",required=True)
    x=sub.add_parser("export");x.add_argument("--source",default="~/maia3-experiment/results/human-fidelity");x.add_argument("--dest",default=str(INPUT))
    for name in ("train","diagnose"):
        x=sub.add_parser(name);x.add_argument("--arm",choices=("engine","human"),required=True);x.add_argument("--architecture",choices=KINDS,required=True)
        x.add_argument("--seed",type=int,choices=SEEDS,required=True);x.add_argument("--threads",type=int,default=4)
        if name=="train":x.add_argument("--stage",type=int,choices=(1,2),required=True)
        else:x.add_argument("--workers",type=int,default=2)
    x=sub.add_parser("aggregate");x.add_argument("--incoming",default="incoming")
    x=sub.add_parser("quality");x.add_argument("--incoming",default="incoming");x.add_argument("--source",default="~/maia3-experiment/results/human-fidelity");x.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    if a.cmd=="export":export_data(a.source,Path(a.dest))
    elif a.cmd=="train":train(a)
    elif a.cmd=="diagnose":diagnose(a)
    elif a.cmd=="aggregate":aggregate(a)
    else:quality(a)
if __name__=="__main__":main()

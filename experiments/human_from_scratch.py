"""Matched human-target arm of the final engine-from-scratch study.

Read-only reuse of the engine data, initialization and schedule. No engine
source, configuration, checkpoint or result is modified. Training differs
only in target label and validation target. Elo remains constant in both.
"""
import argparse,json,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from experiments import engine_from_scratch as e
from experiments.engine_from_scratch import (
    KINDS,SEEDS,FIELDS,SEED,initial,encoder_digest,board_features,score,
    save,atomic_npz,sha,dump,read,unpack,inputs,digest,
)
ROOT=None
DATA=None
META=None
ENGINE_ROOT=None

def init_worker(root,engine_root,meta,threads):
    global ROOT,DATA,META,ENGINE_ROOT
    ROOT=Path(root);ENGINE_ROOT=Path(engine_root);META=meta
    # Use the original engine implementation for evaluation and LR schedule.
    e.initialize_worker(engine_root,meta["engine_config"],threads)
    DATA=e.DATA

def get_batch(ds,ix):
    x,own,opp,a,_=e.get_batch(ds,ix)
    return x,own,opp,a,torch.from_numpy(ds["labels"][ix].astype(np.int64))

def evaluate(*args,**kwargs):
    return e.evaluate(*args,**kwargs)

def lr_at(t):return e.lr_at(t)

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
    opt=torch.optim.AdamW(params,lr=META["engine_config"]["lr"],betas=(.9,.999),eps=1e-8,weight_decay=.01)
    schedule=torch.randint(len(DATA["train"]["labels"]),(META["engine_config"]["steps"],META["engine_config"]["batch_size"]),generator=torch.Generator().manual_seed(seed)).numpy()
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
        v=val["targets"]["human"]["nll"]
        history.append({"step":step,"validation":val,"training_loss":loss_sum/loss_n if loss_n else None})
        # Retain every scheduled weight snapshot, independently of resume/best.
        archive=folder/"trajectory";archive.mkdir(exist_ok=True)
        path=archive/f"step-{step:06d}.pt"
        save(path,snapshot(step))
        if v<best:
            best=v;beststep=step;bestpath=folder/f"best-{step:06d}.pt";save(bestpath,snapshot(step))
        loss_sum=0.;loss_n=0
        print("human_scratch",kind,seed,step,val["targets"]["human"],"best",beststep,flush=True)
    def persist(step):
        save(resume,{**snapshot(step),"optimizer":opt.state_dict(),"rng":torch.get_rng_state(),
            "history":history,"best":best,"beststep":beststep,"loss_sum":loss_sum,"loss_n":loss_n})
        for p in folder.glob("best-*.pt"):
            if p!=bestpath:p.unlink()
    if not history:record(0);persist(0)
    for t in range(start,META["engine_config"]["steps"]):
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
        if step in META["engine_config"]["checkpoints"]:record(step)
        if step in META["engine_config"]["checkpoints"] or step%250==0:persist(step)
    if encoder_digest(m)==initial_hash:raise ValueError("encoder did not learn")
    # Test exactly once after fixed training budget; no test-based selection.
    final,fr,fp=evaluate(m,h,"test",include_rows=True)
    state=torch.load(bestpath,weights_only=True,map_location="cpu")
    m.load_state_dict(state["encoder"]);h.load_state_dict(state["head"])
    selected,sr,sp=evaluate(m,h,"test",include_rows=True)
    atomic_npz(folder/"test_metrics.npz",selected=sr,final=fr,selected_action=sp,final_action=fp)
    result={"architecture":kind,"seed":seed,"initial_encoder_sha256":initial_hash,
        "trainable_encoder_parameters":sum(p.numel() for p in m.parameters() if p.requires_grad),
        "head_parameters":sum(p.numel() for p in h.parameters()),"steps":META["engine_config"]["steps"],
        "history":history,"best_step":beststep,"best_validation_nll":best,
        "convergence_diagnostic":{"last_validation_nll":history[-1]["validation"]["targets"]["human"]["nll"],
          "last_minus_best":history[-1]["validation"]["targets"]["human"]["nll"]-best,
          "best_at_last_checkpoint":beststep==META["engine_config"]["steps"],
          "last_two_validation_delta":history[-1]["validation"]["targets"]["human"]["nll"]-history[-2]["validation"]["targets"]["human"]["nll"]},
        "best_checkpoint":str(bestpath),"best_sha256":sha(bestpath),"selected_test":selected,"final_test":final,
        "trajectory":[{"step":int(p.stem.split("-")[-1]),"path":str(p),"sha256":sha(p)} for p in sorted((folder/"trajectory").glob("step-*.pt"))],
        "test_metrics":str(folder/"test_metrics.npz"),"test_metrics_sha256":sha(folder/"test_metrics.npz")}
    dump(result_path,result);return result


def verify_data(root):
    meta=read(root/"config.json")
    if meta["protocol"]!=e.PROTOCOL or meta["script_sha256"]!=sha(e.__file__):
        raise ValueError("engine source/config mismatch")
    if meta["architectures"]!=list(KINDS) or meta["seeds"]!=list(SEEDS):
        raise ValueError("architecture/seed mismatch")
    if json.loads(json.dumps(vars(e.cfg())))!=meta["model_config"]:
        raise ValueError("model configuration changed")
    if str(torch.__version__)!=meta["torch"]:raise ValueError("torch version changed")
    games={};manifests={}
    for split in ("train","val","test"):
        folder=root/"data"/split
        p=folder/"manifest.json"
        if not p.exists():raise ValueError("engine data not yet ready: "+split)
        m=read(p)
        for k,v in m["hashes"].items():
            if sha(folder/k)!=v:raise ValueError("engine data changed: "+k)
        with np.load(folder/"targets.npz",allow_pickle=False) as z:
            ids=z["ids"];games[split]=z["games"]
            if digest(ids)!=meta["splits"][split]["row_sha256"] or m["ids_sha256"]!=digest(ids):
                raise ValueError("split row identity mismatch")
            ds=unpack(folder)
            if len(ids)!=meta["sizes"][split] or len(ds["labels"])!=len(ids):
                raise ValueError("split size mismatch")
            for y in (ds["labels"],z["engine"],z["deep"]):
                if (y<0).any() or (y>=ds["counts"]).any():raise ValueError("illegal label")
        manifests[split]=sha(p)
    for i,k in enumerate(games):
        for j in list(games)[i+1:]:
            if np.intersect1d(games[k],games[j]).size:raise ValueError("game leakage")
    return meta,manifests

def collect(runs,meta):
    expected={(k,s) for k in KINDS for s in SEEDS}
    if len(runs)!=len(expected) or {(r["architecture"],r["seed"]) for r in runs}!=expected:
        raise ValueError("missing or duplicate runs")
    result={}
    for r in runs:
        if r["steps"]!=meta["steps"] or [x["step"] for x in r["history"]]!=meta["checkpoints"]:
            raise ValueError("training budget mismatch")
        p=Path(r["test_metrics"])
        if sha(p)!=r["test_metrics_sha256"]:raise ValueError("test metrics changed")
        with np.load(p,allow_pickle=False) as z:
            a=z["selected"].astype(np.float64);f=z["final"].astype(np.float64)
        if a.shape!=(meta["sizes"]["test"],3,len(FIELDS)) or f.shape!=a.shape or not np.isfinite(a).all() or not np.isfinite(f).all():
            raise ValueError("invalid test metrics")
        for name,v in (("selected_test",a),("final_test",f)):
            for j,t in enumerate(("engine","deep_engine","human")):
                np.testing.assert_allclose(v[:,j].mean(0),[r[name]["targets"][t][key] for key in FIELDS],rtol=1e-8,atol=1e-10)
        result[r["architecture"],r["seed"]]=(r,a,f)
    return result

def paired_report(engine_root,root,meta,er,hr):
    engine=collect(er,meta);human=collect(hr,meta)
    for key in engine:
        a,b=engine[key][0],human[key][0]
        if a["initial_encoder_sha256"]!=b["initial_encoder_sha256"]:
            raise ValueError("initial encoder mismatch")
        for name in ("trainable_encoder_parameters","head_parameters"):
            if a[name]!=b[name]:raise ValueError("parameter count mismatch")
        # Step-zero evaluation must agree on every target, not only training target.
        for t in ("engine","deep_engine","human"):
            np.testing.assert_allclose([a["history"][0]["validation"]["targets"][t][k] for k in FIELDS],
                [b["history"][0]["validation"]["targets"][t][k] for k in FIELDS],rtol=1e-7,atol=1e-8)
        for r,target in ((a,"engine"),(b,"human")):
            best=min(r["history"],key=lambda v:v["validation"]["targets"][target]["nll"])
            if r["best_step"]!=best["step"]:raise ValueError("selection mismatch")
    with np.load(engine_root/"data"/"test"/"targets.npz",allow_pickle=False) as z:
        games=z["games"];agreement=z["engine"]==z["deep"]
    _,gi=np.unique(games,return_inverse=True);ng=int(gi.max()+1);den=np.bincount(gi)
    def ci(d):
        # d is (seeds, positions, metrics). Conditional game-cluster bootstrap.
        x=d.mean(0)
        num=np.stack([np.bincount(gi,weights=x[:,i]) for i in range(x.shape[1])],1)
        rng=np.random.default_rng(SEED+41);draw=[]
        for _ in range(32):
            w=rng.multinomial(ng,np.full(ng,1/ng),size=64)
            draw.append((w@num)/(w@den)[:,None])
        draw=np.concatenate(draw)
        bounds=np.quantile(draw,[.025,.975],axis=0)
        # Three planned CAH-control contrasts; simultaneous NLL bounds by Bonferroni.
        adj=np.quantile(draw,[.05/6,1-.05/6],axis=0)
        return {k:{"delta":float(x[:,i].mean()),"ci95":bounds[:,i].tolist(),
            "ci_bonferroni_three":adj[:,i].tolist(),"seed_deltas":d[:,:,i].mean(1).tolist()} for i,k in enumerate(FIELDS)}
    targets=("engine","deep_engine","human")
    arms={"engine":engine,"human":human}
    arrays={arm:{k:np.stack([rs[k,s][1] for s in SEEDS]) for k in KINDS} for arm,rs in arms.items()}
    means={arm:{k:{t:dict(zip(FIELDS,v.mean((0,1))[i].tolist())) for i,t in enumerate(targets)} for k,v in by.items()} for arm,by in arrays.items()}
    final_means={arm:{k:{t:dict(zip(FIELDS,np.stack([rs[k,s][2] for s in SEEDS]).mean((0,1))[i].tolist())) for i,t in enumerate(targets)} for k in KINDS} for arm,rs in arms.items()}
    interactions={}
    for k in KINDS:
        if k=="CAH":continue
        h=arrays["human"]["CAH"][:,:,2]-arrays["human"][k][:,:,2]
        en=arrays["engine"]["CAH"][:,:,0]-arrays["engine"][k][:,:,0]
        deep=arrays["engine"]["CAH"][:,:,1]-arrays["engine"][k][:,:,1]
        interactions[k]={"human_CAH_minus_control":ci(h),"engine_CAH_minus_control":ci(en),
            "deep_engine_CAH_minus_control":ci(deep),"engine_minus_human_interaction":ci(en-h),
            "deep_engine_minus_human_interaction":ci(deep-h)}
    # Cross-evaluation on the SAME reference target for each pair of training arms.
    cross={k:{t:ci(arrays["engine"][k][:,:,i]-arrays["human"][k][:,:,i]) for i,t in enumerate(targets)} for k in KINDS}
    report={"engine_config":meta,"human_config":read(root/"config.json"),"games":ng,
        "test_rows":len(games),"engine_reference_agreement_rows":int(agreement.sum()),
        "selected_test_means":means,"final_test_means":final_means,
        "interactions":interactions,"engine_training_minus_human_training_same_test_target":cross,
        "primary_interaction":"(CAH minus control engine NLL on engine-trained arm) minus (CAH minus control human NLL on human-trained arm)",
        "primary_control":"GLOBAL; BASE and LOCAL-FFN additional planned comparisons",
        "bootstrap":"2048 paired game-cluster replicates, conditional on three fixed seeds; nominal CI and Bonferroni three-comparison bounds; per-seed contrasts included",
        "limitations":["Both arms use fixed Elo=1600; not a skill-conditioned human imitation study.",
            "Differences between own-target NLL effects compare two distinct label distributions; cross-target evaluation is also reported.",
            "Game-disjoint within this study; ALLIE corpus previously used for diagnostics, not a newly untouched benchmark.",
            "Fixed shared optimizer schedule does not establish each architecture's globally optimal performance.",
            "No test-driven training decisions. Statistical intervals conditional on the three seeds."]}
    return report


def joint_quality(args,engine_root,root,hf,meta,er,hr):
    # Same predetermined quality subset and forced-root budget as engine arm.
    # Reuse the already evaluated engine candidates, search only missing moves.
    from experiments.allie_behavior import read_rows
    from experiments.allie_error import replay_tasks,engine_identity
    import pyarrow as pa
    import pyarrow.parquet as pq
    folder=root/"joint_quality";folder.mkdir(exist_ok=True)
    with np.load(engine_root/"data"/"test"/"targets.npz",allow_pickle=False) as z:
        allids=z["ids"];allref=z["deep"];games=z["games"]
    ix=np.sort(np.random.default_rng(SEED+2).choice(len(allids),meta["quality_rows"],replace=False))
    ids=allids[ix];ref=allref[ix]
    records=[(arm,r) for arm,rr in (("engine",er),("human",hr))
             for r in sorted(rr,key=lambda x:(x["architecture"],x["seed"]))]
    cols=[]
    for arm,r in records:
        p=Path(r["test_metrics"])
        if sha(p)!=r["test_metrics_sha256"]:raise ValueError("predictions changed")
        with np.load(p,allow_pickle=False) as z:cols.append(z["selected_action"][ix].astype(np.int64))
    pred=np.stack(cols,1);candidate=np.concatenate((pred,ref[:,None]),1)
    cfg={"ids_sha256":digest(ids),"candidates_sha256":digest(candidate),
         "records":[[arm,r["architecture"],r["seed"],r["best_sha256"]] for arm,r in records],
         "engine":meta["engine"],"nodes":meta["quality_nodes"]}
    cp=folder/"config.json"
    if cp.exists() and read(cp)!=cfg:raise ValueError("joint quality config mismatch")
    dump(cp,cfg)
    oldpath=engine_root/"quality"/"quality_metrics.npz"
    oldcfg=read(engine_root/"quality"/"config.json")
    if oldcfg["nodes"]!=meta["quality_nodes"] or oldcfg["engine"]!=meta["engine"]:
        raise ValueError("engine quality reference mismatch")
    with np.load(oldpath,allow_pickle=False) as z:
        if not np.array_equal(z["ids"],ids) or not np.array_equal(z["deep_reference"],ref) or not np.array_equal(z["predictions"],pred[:,:len(er)]):
            raise ValueError("engine quality rows/predictions mismatch")
        oldpoints=z["points"].copy()
    if oldpoints.shape!=(len(ids),len(er)+1) or not np.isfinite(oldpoints).all() or (oldpoints<0).any() or (oldpoints>1).any():
        raise ValueError("invalid cached engine quality")
    known=[]
    for i,row in enumerate(oldpoints):
        d={}
        for j,v in zip(np.r_[pred[i,:len(er)],ref[i]],row):
            if int(j) in d and abs(d[int(j)]-float(v))>1e-12:raise ValueError("inconsistent cached forced-root score")
            d[int(j)]=float(v)
        known.append(d)
    audit=read(hf/"distribution_audit.json");raw=read(hf/"allie_raw_schema.json")
    al=pq.read_table(hf/"allie_history_alignment.parquet",columns=["row_index","matches","raw_game_index","game_id","ply","oldest_board"])
    if sha(hf/"allie_history_alignment.parquet")!=meta["alignment_sha256"] or sha(Path(raw["path"]))!=meta["raw_sha256"] or sha(Path(audit["inputs"]["allie"]["path"]))!=meta["allie_sha256"]:
        raise ValueError("quality source changed")
    tasks,_,counts,_=replay_tasks(Path(raw["path"]),read_rows(Path(audit["inputs"]["allie"]["path"]),ids),al.take(pa.array(ids)))
    if (candidate<0).any() or (candidate>=counts[:,None]).any():raise ValueError("illegal predicted action")
    missing=[sorted(set(map(int,row))-set(known[i])) for i,row in enumerate(candidate)]
    engine=Path(meta["engine"]["binary"])
    if engine_identity(engine)!=meta["engine"]:raise ValueError("engine changed")
    points=np.empty(candidate.shape,np.float64)
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context("spawn"),
            initializer=e.quality_init,initargs=(str(engine),meta["quality_nodes"])) as pool:
        for lo in range(0,len(ids),32):
            hi=min(lo+32,len(ids));path=folder/f"points-{lo:06d}.npz"
            if not path.exists():
                tasklist=[(*tasks[i],missing[i]) for i in range(lo,hi) if missing[i]]
                for i,values in pool.map(e.quality_position,tasklist,chunksize=1):
                    known[i].update(zip(missing[i],map(float,values)))
                v=np.array([[known[i][int(j)] for j in candidate[i]] for i in range(lo,hi)])
                atomic_npz(path,ids=ids[lo:hi],points=v)
                print("matched_quality",hi,"/",len(ids),flush=True)
            with np.load(path,allow_pickle=False) as z:
                if not np.array_equal(z["ids"],ids[lo:hi]) or z["points"].shape!=(hi-lo,candidate.shape[1]):
                    raise ValueError("joint quality chunk mismatch")
                points[lo:hi]=z["points"]
    if not np.isfinite(points).all() or (points<0).any() or (points>1).any():raise ValueError("bad quality values")
    gap=points[:,-1,None]-points[:,:-1];regret=points.max(1,keepdims=True)-points[:,:-1]
    metrics=np.stack((regret,gap,regret<=.01,regret<=.05),2)
    fields=e.QUALITY_FIELDS
    by={};means={};per_seed=[]
    for arm in ("engine","human"):
        by[arm]={};means[arm]={}
        for k in KINDS:
            js=[j for j,(a,r) in enumerate(records) if a==arm and r["architecture"]==k]
            by[arm][k]=metrics[:,js,:].mean(1)
            means[arm][k]=dict(zip(fields,by[arm][k].mean(0).tolist()))
    for j,(arm,r) in enumerate(records):
        per_seed.append({"arm":arm,"architecture":r["architecture"],"seed":r["seed"],**dict(zip(fields,metrics[:,j].mean(0).tolist()))})
    _,gi=np.unique(games[ix],return_inverse=True);ng=int(gi.max()+1);den=np.bincount(gi)
    def ci(d):
        num=np.stack([np.bincount(gi,weights=d[:,i]) for i in range(len(fields))],1)
        rng=np.random.default_rng(SEED+42);draw=[]
        for _ in range(16):
            w=rng.multinomial(ng,np.full(ng,1/ng),size=64);draw.append((w@num)/(w@den)[:,None])
        b=np.quantile(np.concatenate(draw),[.025,.975],axis=0)
        return {k:{"delta":float(d[:,j].mean()),"ci95":b[:,j].tolist()} for j,k in enumerate(fields)}
    comparisons={}
    for k in KINDS:
        if k=="CAH":continue
        en=by["engine"]["CAH"]-by["engine"][k];hu=by["human"]["CAH"]-by["human"][k]
        comparisons[k]={"engine_CAH_minus_control":ci(en),"human_CAH_minus_control":ci(hu),"interaction":ci(en-hu)}
    atomic_npz(folder/"metrics.npz",ids=ids,games=games[ix],predictions=pred,reference=ref,points=points,metrics=metrics)
    report={"config":cfg,"rows":len(ids),"games":ng,"means":means,"per_seed":per_seed,
        "CAH_minus_controls":comparisons,"new_forced_root_evaluations":sum(map(len,missing)),
        "reference":"Common union of 24 model argmax moves plus deeper PV; not exhaustive legal-move optimum.",
        "bootstrap":"1024 paired game-cluster replicates conditional on three fixed seeds, nominal intervals.",
        "interpretation":"Engine WDL quality is not human imitation fidelity."}
    dump(folder/"summary.json",report)
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",default="results/human-fidelity");p.add_argument("--engine-dir");p.add_argument("--run-dir")
    p.add_argument("--workers",type=int,default=4);p.add_argument("--compare-only",action="store_true")
    args=p.parse_args()
    if args.workers<1:p.error("workers must be positive")
    hf=Path(args.output).resolve();engine_root=Path(args.engine_dir).resolve() if args.engine_dir else hf/"engine_scratch_final_v2"
    root=Path(args.run_dir).resolve() if args.run_dir else hf/"human_scratch_matched_v1"
    if root==engine_root:raise ValueError("human output must be separate")
    root.mkdir(parents=True,exist_ok=True)
    ec,manifests=verify_data(engine_root)
    threads=ec["threads_per_worker"];torch.set_num_threads(threads);torch.set_num_interop_threads(1)
    meta={"protocol":"human_scratch_matched_v1","target":"human","engine_config":ec,
          "engine_config_sha256":sha(engine_root/"config.json"),"data_manifest_sha256":manifests,
          "script_sha256":sha(__file__)}
    cp=root/"config.json"
    if cp.exists() and read(cp)!=meta:raise ValueError("human resume configuration mismatch")
    dump(cp,meta)
    summary=root/"summary.json"
    if args.compare_only:
        hr=read(summary)["runs"]
    else:
        tasks=[(k,s) for s in SEEDS for k in KINDS]
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context("spawn"),
                initializer=init_worker,initargs=(str(root),str(engine_root),meta,threads)) as pool:
            fs=[pool.submit(train,t) for t in tasks];hr=[f.result() for f in as_completed(fs)]
        collect(hr,ec)
        result={"config":meta,"runs":hr,"selection":"minimum validation human NLL"}
        dump(summary,result);dump(hf/"human_scratch_matched_summary.json",result)
        print("completed human arm",summary,flush=True)
    ep=engine_root/"summary.json"
    if not ep.exists():
        if args.compare_only:raise ValueError("engine summary not available")
        print("Engine arm not finished. Run --compare-only after both arms finish.",flush=True)
        return
    er=read(ep)
    if er["config"]!=ec:raise ValueError("engine summary configuration mismatch")
    report=paired_report(engine_root,root,ec,er["runs"],hr)
    report["joint_move_quality"]=joint_quality(args,engine_root,root,hf,ec,er["runs"],hr)
    dump(hf/"matched_objective_summary.json",report)
    print("completed matched comparison",hf/"matched_objective_summary.json",flush=True)

if __name__=="__main__":main()

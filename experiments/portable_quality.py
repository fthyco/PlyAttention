"""Original joint move-quality protocol with portable Stockfish location.

Only the local source-config/path requirement is replaced by an explicit binary
path. The portable input's original hashes and exact engine identity are checked.
The forced-root scoring, candidate selection and bootstrap are unchanged.
"""
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
from experiments.cloud_scratch import e, ROOT, INPUT, KINDS, verify_input, load_compact, engine_identity

def quality(args):
    meta=verify_input();runs,_,_=load_compact(args.incoming)
    binary=Path(args.stockfish).expanduser().resolve()
    if not binary.is_file():raise FileNotFoundError(binary)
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
    p=argparse.ArgumentParser()
    p.add_argument("--stockfish",required=True)
    p.add_argument("--incoming",default="incoming")
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    if args.workers<1:p.error("workers must be positive")
    quality(args)

if __name__=="__main__":main()

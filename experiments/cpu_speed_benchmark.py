"""CPU training-throughput microbenchmark, not a predictive-quality experiment.

Uses deterministic legal chess positions and actual scratch training forward,
backward, clipping, optimizer and batch construction. No external dataset,
Stockfish, model weights, or training-run output is touched.
"""
import argparse, hashlib, json, os, platform, time
from collections import deque
from pathlib import Path
import chess
import numpy as np
import torch
import torch.nn.functional as F
from experiments import engine_from_scratch as e
from experiments.allie_history import encode
from maia3.actions import legal_moves_to_actions

def dataset(n=2048):
    rng=np.random.default_rng(20261207)
    pieces=[];legal=[];labels=[]
    while len(labels)<n:
        b=chess.Board();hist=deque([encode(b)],maxlen=8)
        for ply in range(120):
            if b.is_game_over():break
            actions=legal_moves_to_actions(b)
            moves=list(b.legal_moves)
            mv=moves[int(rng.integers(len(moves)))]
            if len(hist)==8:
                ids=[a[4] for a in actions]
                pieces.append(np.frombuffer(b"".join(hist),np.uint8).reshape(8,64))
                legal.append(ids);labels.append(int(rng.integers(len(ids))))
                if len(labels)==n:break
            b.push(mv);hist.append(encode(b))
    v=np.full((n,256),-1,np.int16)
    for i,x in enumerate(legal):v[i,:len(x)]=x
    y=np.asarray(labels,np.int64)
    return {"pieces":np.stack(pieces),"own":np.full(n,e.ELO,np.int32),
        "opp":np.full(n,e.ELO,np.int32),"legal":v,"labels":y,
        "counts":np.asarray([len(x) for x in legal],np.int64),"engine":y}

def main():
    p=argparse.ArgumentParser();p.add_argument("--architecture",choices=e.KINDS,default="CAH")
    p.add_argument("--threads",type=int,default=1);p.add_argument("--steps",type=int,default=500)
    p.add_argument("--warmup",type=int,default=30);p.add_argument("--output",required=True)
    a=p.parse_args()
    if min(a.steps,a.threads,a.warmup)<1:p.error("positive budgets")
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    data=dataset();m,h=e.initial(a.architecture,42)
    m.eval();h.train()
    params=[p for p in m.parameters() if p.requires_grad]+list(h.parameters())
    opt=torch.optim.AdamW(params,lr=3e-4,betas=(.9,.999),eps=1e-8,weight_decay=.01)
    ids=torch.randint(len(data["labels"]),(a.warmup+a.steps,32),generator=torch.Generator().manual_seed(42)).numpy()
    # Match the final study's LR schedule, including warmup.
    e.META={"warmup":500,"steps":50000,"lr":3e-4,"minimum_lr":3e-5}
    timings=[];losses=[]
    for t,ix in enumerate(ids):
        start=time.perf_counter()
        for g in opt.param_groups:g["lr"]=e.lr_at(t)
        x,own,opp,act,y=e.get_batch(data,ix)
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(e.score(h,e.board_features(m,x,own,opp),act),y)
        if not torch.isfinite(loss):raise ValueError("nonfinite benchmark loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,3.5,error_if_nonfinite=True);opt.step()
        scalar=float(loss.detach());elapsed=time.perf_counter()-start
        if t>=a.warmup:
            timings.append(elapsed);losses.append(scalar)
            if len(timings)%100==0:print("benchmark",a.architecture,a.threads,len(timings),sum(timings),flush=True)
    elapsed=sum(timings)
    cpu=platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu=next((l.split(":",1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name")),cpu)
    dig=hashlib.sha256()
    for k,v in data.items():dig.update(k.encode());dig.update(v.tobytes())
    result={"architecture":a.architecture,"threads":a.threads,"steps":a.steps,"warmup":a.warmup,
        "batch_size":32,"dataset_sha256":dig.hexdigest(),"cpu":cpu,"logical_cpus":os.cpu_count(),
        "affinity_cpus":len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
        "torch":str(torch.__version__),"python":platform.python_version(),"platform":platform.platform(),
        "runner":os.getenv("RUNNER_NAME","local"),"trainable_parameters":sum(p.numel() for p in params),
        "elapsed_seconds":elapsed,"steps_per_second":a.steps/elapsed,"positions_per_second":32*a.steps/elapsed,
        "median_step_seconds":float(np.median(timings)),"p95_step_seconds":float(np.quantile(timings,.95)),
        "mean_legal_moves":float(data["counts"].mean()),"last_loss":losses[-1],
        "limitations":"Deterministic random-play legal positions and synthetic legal targets; timing only. Excludes data preparation, validation, checkpoint I/O, queue and dependencies."}
    dest=Path(a.output);dest.parent.mkdir(parents=True,exist_ok=True);e.dump(dest,result)
    print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__":main()

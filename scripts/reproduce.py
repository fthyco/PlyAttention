"""Portable replay of cloud_adaptive_paired_v1. Run from repository root."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "cloud-study/input"
INCOMING = ROOT / "incoming"
MANIFEST = json.loads((ROOT / "reproduction/artifacts.json").read_text())
ARMS = ("engine", "human")
KINDS = ("BASE", "LOCAL-FFN", "GLOBAL", "CAH")
SEEDS = (42, 123, 456)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def verify_input(root):
    config = root / "config.json"
    if sha(config) != MANIFEST["cloud_input"]["config_sha256"]:
        raise ValueError("Not the exact archived input config")
    meta = json.loads(config.read_text())
    for name, digest in meta["payload_sha256"].items():
        if sha(root / name) != digest:
            raise ValueError(f"Input hash mismatch: {name}")
    return meta

def extract_input(archive, tmp):
    # Support both the published release ZIP and the original input ZIP.
    with zipfile.ZipFile(archive) as z:
        member = MANIFEST["cloud_input"]["release_member"]
        if member in z.namelist():
            if sha(archive) != MANIFEST["release"]["data"]["sha256"]:
                raise ValueError("Release data archive checksum mismatch")
            inner = tmp / member
            with z.open(member) as src, inner.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            if sha(inner) != MANIFEST["cloud_input"]["downloaded_zip_sha256"]:
                raise ValueError("Original input ZIP checksum mismatch")
            extract_input(inner, tmp)
            inner.unlink()
            return
        for item in z.infolist():
            dest = (tmp / item.filename).resolve()
            if not dest.is_relative_to(tmp.resolve()):
                raise ValueError("Unsafe archive path")
        z.extractall(tmp)

def install_input(archive, download):
    if INPUT.exists():
        return verify_input(INPUT)
    INPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=INPUT.parent) as td:
        tmp = Path(td)
        if archive:
            extract_input(archive, tmp)
        elif download:
            package = tmp / "release.zip"
            print("Downloading PlyAttention release data...", flush=True)
            with urllib.request.urlopen(MANIFEST["release"]["data"]["url"], timeout=120) as src, package.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            if sha(package) != MANIFEST["release"]["data"]["sha256"]:
                raise ValueError("Release data archive checksum mismatch")
            extract_input(package, tmp)
            package.unlink()
        else:
            raise FileNotFoundError("Use --input /path/to/PlyAttention_Experimental_Data.zip or --download-original")
        verify_input(tmp)
        shutil.copytree(tmp, INPUT)
    return verify_input(INPUT)

def command(module, *args, threads=4):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
               OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               OPENBLAS_NUM_THREADS=str(threads))
    subprocess.run([sys.executable, "-u", "-m", module, *map(str, args)],
                   cwd=ROOT, env=env, check=True)

def matrix(arm, phase, jobs, threads, stage=None):
    def task(pair):
        kind, seed = pair
        args = [phase, "--arm", arm, "--architecture", kind, "--seed", seed,
                "--threads", threads]
        if stage is not None:
            args += ["--stage", stage]
        if phase == "diagnose":
            args += ["--workers", 1]
        command("experiments.cloud_scratch", *args, threads=threads)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(task, [(k, s) for k in KINDS for s in SEEDS]))

def stage_compact():
    for arm in ARMS:
        for kind in KINDS:
            for seed in SEEDS:
                source = ROOT / "cloud-study/compact" / arm / kind / str(seed)
                dest = INCOMING / f"compact-{arm}-{kind}-{seed}"
                if source.is_dir():
                    shutil.copytree(source, dest, dirs_exist_ok=True)
                elif not dest.is_dir():
                    raise FileNotFoundError(source)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, help="Published data release ZIP or original cloud-input.zip")
    p.add_argument("--download-original", action="store_true", help="Download verified public PlyAttention release data")
    p.add_argument("--phase", choices=("verify", "train", "diagnose", "aggregate", "quality", "all"), default="verify")
    p.add_argument("--jobs", type=int, default=1, help="Concurrent model processes")
    p.add_argument("--threads", type=int, default=4, help="Torch threads per process")
    p.add_argument("--stockfish", type=Path, help="Exact original Stockfish binary for quality")
    p.add_argument("--quality-workers", type=int, default=4)
    a = p.parse_args()
    if min(a.jobs, a.threads, a.quality_workers) < 1:
        p.error("Positive worker/thread counts required")
    if a.phase == "quality" and a.stockfish is None:
        p.error("--stockfish is required for quality")
    archive = a.input.expanduser().resolve() if a.input else None
    if a.stockfish is not None:
        a.stockfish = a.stockfish.expanduser().resolve()
    os.chdir(ROOT)
    meta = install_input(archive, a.download_original)
    print("Verified original packed dataset:", meta["sizes"], flush=True)
    if a.phase in ("train", "all"):
        for arm in ARMS:
            for stage in (1, 2):
                matrix(arm, "train", a.jobs, a.threads, stage)
    if a.phase in ("diagnose", "all"):
        for arm in ARMS:
            # Diagnostics share a probe path in the unchanged original implementation.
            # Serialize model processes locally; each still uses the requested Torch threads.
            matrix(arm, "diagnose", 1, a.threads)
    if a.phase in ("aggregate", "all"):
        stage_compact()
        command("experiments.cloud_scratch", "aggregate", "--incoming", INCOMING, threads=a.threads)
    if a.phase == "quality" or (a.phase == "all" and a.stockfish is not None):
        stage_compact()
        command("experiments.portable_quality", "--incoming", INCOMING,
                "--stockfish", a.stockfish.resolve(), "--workers", a.quality_workers, threads=1)
    elif a.phase == "all":
        print("Move-quality replay skipped: supply --stockfish with the exact archived binary.")

if __name__ == "__main__":
    main()

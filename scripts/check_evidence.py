"""Verify the archived evidence or report deviations in a completed replay."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "reproduction/artifacts.json").read_text())
REFERENCE = ROOT / "experiments/results"

def table(name):
    with (REFERENCE / name).open(newline="") as f:
        return list(csv.DictReader(f))

def records(load):
    test = {}
    for arm in ("engine", "human"):
        for r in load(arm + "/summary.json")["runs"]:
            key = (arm, r["architecture"], str(r["seed"]))
            a = r["selected_test"]["targets"][arm]
            test[key] = {"selected_step": r["best_step"], "stop_step": r["steps"],
                         "selected_nll": a["nll"], "selected_accuracy": a["accuracy"],
                         "common8000_nll": r["common_8000_test"]["targets"][arm]["nll"],
                         "final_nll": r["final_test"]["targets"][arm]["nll"]}
    m = load("scratch_mechanisms_summary.json")
    index = {(r["arm"], r["architecture"], r["seed"], r["step"]): r for r in m["checkpoints"]}
    cka = {(r["arm"], r["seed"], r["step"]): r["cka"] for r in m["cross_cka"]
           if r["comparison"] == "matched_step_CAH_vs_control" and r.get("control") == "GLOBAL"}
    mechanisms = {}
    for arm in ("engine", "human"):
        for seed in (42, 123, 456):
            for step in (0, 8000):
                a, g = (index[arm, k, seed, step] for k in ("CAH", "GLOBAL"))
                c = cka[arm, seed, step]
                mechanisms[(arm, str(seed), str(step))] = {
                    "final_action_rank": a["representation_stats"]["final_action"]["effective_rank"],
                    "global_final_action_rank": g["representation_stats"]["final_action"]["effective_rank"],
                    "cka_final_action": c["final_action"], "cka_board": c["board"],
                    "cka_context": c["context"],
                    "shared_delta_nll": a["context_interventions"]["shared"]["delta_nll"][arm],
                    "cyclic_delta_nll": a["context_interventions"]["cyclic"]["delta_nll"][arm]}
    return test, mechanisms

def compare(name, keys, data, exact):
    ref = table(name)
    if {tuple(r[k] for k in keys) for r in ref} != set(data):
        raise ValueError(f"Row identities differ: {name}")
    diffs, step_changes = {}, []
    for r in ref:
        key = tuple(r[k] for k in keys)
        for field, value in data[key].items():
            delta = abs(float(r[field]) - float(value))
            if field in ("selected_step", "stop_step") and delta:
                step_changes.append((key, field, r[field], value))
            diffs[field] = max(diffs.get(field, 0.0), delta)
    if exact and any(v > 5.1e-10 for v in diffs.values()):
        raise ValueError(f"Reference CSV mismatch: {name}: {diffs}")
    print(name, "max absolute differences:", json.dumps(diffs, sort_keys=True))
    for row in step_changes:
        print("Different adaptive step:", row)

def run(load, exact):
    t, m = records(load)
    compare("paired_scratch_test.csv", ("arm", "architecture", "seed"), t, exact)
    compare("paired_scratch_mechanisms.csv", ("arm", "seed", "step"), m, exact)

def verify_archive(z):
    for name, digest in MANIFEST["final_evidence"]["files_sha256"].items():
        if hashlib.sha256(z.read(name)).hexdigest() != digest:
            raise ValueError(f"Evidence hash mismatch: {name}")
    run(lambda name: json.loads(z.read(name)), True)
    print("Verified all archived final evidence hashes and reference CSVs.")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--archive", type=Path)
    g.add_argument("--directory", type=Path)
    a = p.parse_args()
    if a.archive:
        with zipfile.ZipFile(a.archive) as z:
            member = MANIFEST["final_evidence"]["release_member"]
            if member in z.namelist():
                with a.archive.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != MANIFEST["release"]["data"]["sha256"]:
                        raise ValueError("Release data archive checksum mismatch")
                payload = z.read(member)
                if hashlib.sha256(payload).hexdigest() != MANIFEST["final_evidence"]["downloaded_zip_sha256"]:
                    raise ValueError("Nested evidence archive checksum mismatch")
                with zipfile.ZipFile(io.BytesIO(payload)) as nested:
                    verify_archive(nested)
            else:
                verify_archive(z)
    else:
        run(lambda name: json.loads((a.directory / name).read_text()), False)

if __name__ == "__main__":
    main()

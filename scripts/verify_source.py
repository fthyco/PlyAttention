"""Verify imported numerical source files against the frozen original Git blobs."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
manifest = json.loads((ROOT / "reproduction/source-manifest.json").read_text())
for name, expected in manifest["source_git_blobs"].items():
    data = (ROOT / name).read_bytes()
    actual = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    if actual != expected:
        raise SystemExit(f"Source mismatch: {name}: {actual} != {expected}")
print(f"Verified {len(manifest['source_git_blobs'])} original Git blobs")

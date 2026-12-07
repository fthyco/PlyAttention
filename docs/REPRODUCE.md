# Reproduction guide

This branch retains the original scientific implementation and protocol identifiers. CAH is the historical identifier for **PlyAttention**. Do not rename it inside old checkpoints or results. The original source was pinned at [049fe516](https://github.com/fthyco/maia3/tree/049fe516d8bc30c278a68f269f60ac3b5647bbf4). The original cloud run was [47809102412](https://github.com/fthyco/maia3/actions/runs/47809102412).

## 1. Environment

Python 3.12 on Linux, CPU-only. The matched scratch study used PyTorch 2.15.0+cpu. Pinning dependencies reproduces the recorded environment, but exact bitwise equivalence across CPU models and library builds is not guaranteed.

```bash
git clone --branch experiment https://github.com/fthyco/PlyAttention.git
cd PlyAttention
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
python -m pip install -r requirements-repro.txt
python -m pip install -e .
python -m scripts.verify_source
```

## 2. Primary study — matched scratch objectives

Original input: 50,000 train / 5,000 validation / 5,000 test, exact history, game-disjoint ALLIE rows; constant 1600 Elo. Engine top moves: Stockfish 17.1 at 8,000 nodes; 32,000-node reference on test. Four models, two targets, three seeds; 24 fresh initializations. All policy-path parameters trained. Auxiliaries are not trained.

Original archive: [cloud-input artifact](https://github.com/fthyco/maia3/actions/runs/47809102412/artifacts/16055006956). Download the original ZIP before expiration, or use `gh auth login` and the explicit download option. Original packed data hashes, source dataset revision, engine checksum and final evidence hashes are recorded in [reproduction/artifacts.json](../reproduction/artifacts.json) and [the original input configuration](../reproduction/input-config.json). No credentials are included. Packed input remains an external asset; redistribution must respect dataset terms.

```bash
# Verify exact data before spending compute.
python -m scripts.reproduce --input /path/to/cloud-input.zip --phase verify
# Alternatively, while the source artifact is available:
python -m scripts.reproduce --download-original --phase verify
# Full training, representation analysis and aggregation.
python -m scripts.reproduce --phase all --jobs 4 --threads 1
# Optional Stockfish quality replication, exact original binary required.
python -m scripts.reproduce --phase quality --stockfish /path/to/stockfish --quality-workers 4
```

The local diagnostic model processes are intentionally serialized to avoid concurrent writes to the shared probe file. Training jobs may run in parallel. The phases can be launched separately: `train`, `diagnose`, `aggregate`, `quality`. Use a clean output directory for a new environment. The original trainer resumes from saved checkpoints, keeps the best validation checkpoint, and stops at the adaptive budget. The 50k cosine horizon, min 8k, patience 6k, delta 0.001 and fixed 8k comparison remain unchanged. Expect substantial CPU time and disk usage (multiple GB of checkpoints and CKA samples). Adjust jobs and threads to available cores.

To run one job:

```bash
python -m experiments.cloud_scratch train --arm engine --architecture CAH --seed 123 --stage 1 --threads 4
python -m experiments.cloud_scratch train --arm engine --architecture CAH --seed 123 --stage 2 --threads 4
python -m experiments.cloud_scratch diagnose --arm engine --architecture CAH --seed 123 --threads 2 --workers 2
```

The aggregated reports appear in `cloud-study/matched_objective_summary.json`, `cloud-study/scratch_mechanisms_summary.json`, and (with exact Stockfish) `cloud-study/joint_move_quality_summary.json`. Compare archived reference CSVs and complete original report, not just accuracy. CKA, effective rank, probes, gradients and interventions use the fixed 1,000-position validation diagnostic set. Test metrics use the held-out 5,000 rows. Bootstrap intervals are conditional on the fixed seeds.

The portable quality wrapper checks exact Stockfish identity against the hashed input and changes only the original machine-specific binary path lookup. If the exact binary is unavailable, do not label another build an exact quality reproduction.

## 3. Frozen encoder, full ALLIE and earlier studies

These are separate protocols, not interchangeable with scratch results. The pinned HF dataset revision is `5d60cb475b0dc3646d8e78a867266ae40b5f3219`. The official 5M checkpoint is checksum-gated. The initial source download needs internet; later phases may run offline after caching. For exact comparison check original dataset, sample, encoder and report hashes. The original early protocols used different environments; this pinned CPU lock reflects the final cloud campaign, not all old local runs.

```bash
python -m experiments.verify
python -m scripts.prepare_frozen
python -m experiments.checkpoint_study pilot
python -m experiments.run_study
python -m experiments.distribution_audit
python -m experiments.allie_reference
python -m experiments.allie_history
python -m experiments.allie_streaming
python -m experiments.allie_behavior
python -m experiments.allie_error --stockfish /path/to/stockfish
python -m experiments.run_remaining_fidelity
python -m experiments.end_to_end --stage all
python -m experiments.engine_adaptation --stockfish /path/to/stockfish
```

The first three ALLIE preparation modules reconstruct the source audit and exact history alignment. If the original packed scratch input has expired, these modules followed by `python -m experiments.engine_from_scratch --prepare-only --stockfish /path/to/stockfish` and `python -m experiments.cloud_scratch export --source results/human-fidelity` regenerate a campaign input. This may produce a different config SHA because the original exporter records environment/path-dependent metadata. The original exact-input wrapper intentionally rejects a regenerated config; use original per-run commands for a clearly labeled regenerated run, and compare split/array hashes against the original manifest. To evaluate archived data without retraining, download the original [final evidence artifact](https://github.com/fthyco/maia3/actions/runs/47809102412/artifacts/16077707442). Actions artifacts expire.

Additional original entry points:
- `experiments.pilot`: early PGN pilot.
- `experiments.cah_campaign_parallel`: earlier cached Lichess campaign (legacy pilot; flags in --help).
- `experiments.cah_campaign`: original sequential variant; retained to reproduce its historical runs.
- `experiments.allie_cache`: alternative cached full ALLIE protocol, substantial storage.
- `experiments.allie_remaining_diagnostics`, `experiments.allie_temporal`, `experiments.allie_joint_scale`: individual secondary diagnostics (also orchestrated by run_remaining_fidelity).
- `experiments.engine_from_scratch`, `experiments.human_from_scratch`, `experiments.scratch_mechanisms`: original fixed-budget local paths, distinct from adaptive cloud replay.
- `experiments.cpu_speed_benchmark`: training-operation speed benchmark.

Original code is retained byte-for-byte to preserve scientific provenance and internal hash guards. Local recovery utilities and legacy runner workflows were omitted. The new convenience entry points do not alter the numerical model or training algorithms.

## 4. Evidence and publication

`experiments/results/` contains the two original tracked preliminary reports and concise extracted reference tables from the final campaign. These CSVs are not a replacement for full reports, per-position arrays, original model weights, or datasets. The source run and exact file checksums are in the manifest. Store the original ZIPs permanently in an appropriate archive or release (subject to external data/weight licenses); the original Actions retention is finite. Do not claim the entire campaign has been rerun in this new repository until that run finishes.

## 5. Verify original reports or compare a reproduced campaign

```bash
# Byte-level verification plus reference-table comparison:
python -m scripts.check_evidence --archive /path/to/final-paired-scratch-evidence.zip
# Numeric differences between your completed campaign and the reference CSVs:
python -m scripts.check_evidence --directory cloud-study
```

The second command reports the largest absolute difference in each comparable metric and checks row identity. It does not impose a universal tolerance across hardware or require an identical adaptive stop step. Differences in stop/selection steps are reported separately.

See [ASSETS.md](../reproduction/ASSETS.md) for the verified experimental data archive and original selected/common-step checkpoints. These are separate binary assets, not stored in Git history. The full trajectory is available from the original stage-2 artifacts while retained, or can be regenerated by training.

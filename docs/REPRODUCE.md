# Reproduction guide

This branch retains the original scientific implementation and protocol identifiers. CAH is the historical identifier for **PlyAttention**. Do not rename it inside old checkpoints or results. The original source commit was `049fe516d8bc30c278a68f269f60ac3b5647bbf4` and the original cloud run ID was `47809102412` (historical provenance).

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

Download the published [experimental data archive](https://github.com/fthyco/PlyAttention/releases/download/1.0.0/PlyAttention_Experimental_Data.zip), which contains the exact `cloud-input.zip` and `final-paired-scratch-evidence.zip`. The reproduction script accepts the outer release ZIP or the extracted input ZIP. The automatic download option uses the public release and verifies its SHA-256, the nested input archive and all input payload hashes. Original source hashes and configuration are in [artifacts.json](../reproduction/artifacts.json) and [input-config.json](../reproduction/input-config.json). No credentials are included. Packed input remains an external asset; redistribution must respect dataset terms.

```bash
# Verify exact data before spending compute.
python -m scripts.reproduce --input /path/to/PlyAttention_Experimental_Data.zip --phase verify
# Alternatively, automatically download the public release:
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

The first three ALLIE preparation modules reconstruct the source audit and exact history alignment. If you need to regenerate the original packed scratch input, these modules followed by `python -m experiments.engine_from_scratch --prepare-only --stockfish /path/to/stockfish` and `python -m experiments.cloud_scratch export --source results/human-fidelity` regenerate a campaign input. This may produce a different config SHA because the original exporter records environment/path-dependent metadata. The original exact-input wrapper intentionally rejects a regenerated config; use original per-run commands for a clearly labeled regenerated run, and compare split/array hashes against the original manifest. To inspect original results without retraining, extract `final-paired-scratch-evidence.zip` from the published data archive.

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

`experiments/results/` contains the two original tracked preliminary reports and concise extracted reference tables from the final campaign. These CSVs are not a replacement for full reports, per-position arrays, original model weights, or datasets. The source run and exact file checksums are in the manifest. The original ZIPs are published in PlyAttention release 1.0.0. Do not claim the entire campaign has been rerun in this new repository until that run finishes.

## 5. Verify original reports or compare a reproduced campaign

```bash
# Byte-level verification plus reference-table comparison:
python -m scripts.check_evidence --archive /path/to/PlyAttention_Experimental_Data.zip
# Numeric differences between your completed campaign and the reference CSVs:
python -m scripts.check_evidence --directory cloud-study
```

The second command reports the largest absolute difference in each comparable metric and checks row identity. It does not impose a universal tolerance across hardware or require an identical adaptive stop step. Differences in stop/selection steps are reported separately.

See [ASSETS.md](../reproduction/ASSETS.md) for the published experimental data and common-step checkpoint archive. Other trajectory weights are not included and may require retraining.

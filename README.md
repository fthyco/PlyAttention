# PlyAttention — Experiments

Move-conditioned contextual representations in chess transformers. Research implementation by Muhammad Fathy.

The [main branch](https://github.com/fthyco/PlyAttention/tree/main) provides the model-only Python API. This branch contains the original model, scientific experiments, data preparation, controls, diagnostics and reproducibility entry points.

## Start here

1. [Reproduction guide](docs/REPRODUCE.md) — environment, exact data, original commands, and local/parallel replay.
2. [Reference test results](experiments/results/paired_scratch_test.csv) — all 24 scratch runs.
3. [Reference representation results](experiments/results/paired_scratch_mechanisms.csv) — paired CAH/GLOBAL initialization and common 8k endpoint.
4. [Artifact manifest](reproduction/artifacts.json) — pinned datasets, checksums and original run.
5. [Reproduction assets](reproduction/ASSETS.md) — published release downloads and evidence verification.
6. [Source manifest](reproduction/source-manifest.json) — unchanged scientific source files and provenance.

## Experiment structure

| Module family | Purpose |
| --- | --- |
| `cloud_scratch`, `engine_from_scratch`, `human_from_scratch` | matched objectives, original training and evaluation |
| `scratch_mechanisms`, `portable_quality` | CKA, geometry, attention, probes, gradients, context interventions and move quality |
| `cah_controls`, `checkpoint_study`, `checkpoint_evaluation`, `run_study` | frozen encoder, parameter-matched controls and trajectory evaluation |
| `distribution_audit`, `allie_reference`, `allie_history`, `allie_streaming` | dataset validation, exact-history reconstruction and full ALLIE evaluation |
| `allie_behavior`, `allie_error`, `allie_temporal`, `allie_remaining_diagnostics` | behavior and secondary diagnostics |
| `allie_joint_scale`, `end_to_end`, `engine_adaptation` | scaling, fine-tuning and transfer |
| `verify`, `pilot`, `cah_campaign*`, `cpu_speed_benchmark` | preliminary verification and historical campaigns |

CAH is the original experimental name of PlyAttention. The old identifiers are retained for exact checkpoint and result compatibility. No performance superiority is implied by the representation results.

Upstream attribution and AGPL-3.0 license: [NOTICE.md](NOTICE.md), [LICENSE](LICENSE). Original scientific source commit: `049fe516d8bc30c278a68f269f60ac3b5647bbf4`. Download the experimental data and weights from [release 1.0.0](https://github.com/fthyco/PlyAttention/releases/tag/1.0.0).

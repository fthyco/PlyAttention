# Experimental assets

The reproduction archive contains machine-generated experimental data and original model weights only. No manuscript, LaTeX sources, or manually authored research documents are included.

| Package | Contents |
| --- | --- |
| `PlyAttention_Experimental_Data.zip` | Exact packed input, original JSON reports, per-position test arrays, retained representations and numeric tables |
| `PlyAttention_Checkpoints_Engine.zip` | Selected and common 8,000-step checkpoints for all 12 engine-target runs |
| `PlyAttention_Checkpoints_Human.zip` | Selected and common 8,000-step checkpoints for all 12 human-target runs |

All 48 included weight files match their original recorded SHA-256. Each package contains a generated file checksum manifest. Archive sizes, hashes and links to all 24 original stage-2 artifacts are recorded in [assets.json](assets.json).

The checkpoint archives are optional for retraining. They support inspection of the selected and common-step models; they do not contain the full 172-checkpoint diagnostic trajectory or optimizer state. For every retained trajectory snapshot, obtain the corresponding original stage-2 artifact while available, or rerun training from the exact input.

The three packages have been prepared and verified but are not yet published as GitHub Release assets. Original Actions artifacts are temporary. External dataset and model terms must be checked before redistribution.

For the repository owner, permanent publication after obtaining the packages:

```bash
gh release create reproduction-v1 \
  PlyAttention_Experimental_Data.zip \
  PlyAttention_Checkpoints_Engine.zip \
  PlyAttention_Checkpoints_Human.zip \
  --repo fthyco/PlyAttention --target experiment \
  --title "PlyAttention experimental assets" \
  --notes "Original experimental data and selected/common-step model checkpoints. SHA-256: reproduction/assets.json."
```

See [REPRODUCE.md](../docs/REPRODUCE.md) for the experimental commands.

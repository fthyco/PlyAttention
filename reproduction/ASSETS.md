# Experimental assets

[Release 1.0.0](https://github.com/fthyco/PlyAttention/releases/tag/1.0.0)

| Package | Contents |
| --- | --- |
| [PlyAttention_Experimental_Data.zip](https://github.com/fthyco/PlyAttention/releases/download/1.0.0/PlyAttention_Experimental_Data.zip) | Exact packed input, original JSON reports, per-position metrics, retained representations and numeric tables |
| [8000steps.zip](https://github.com/fthyco/PlyAttention/releases/download/1.0.0/8000steps.zip) | Common-step checkpoint archive (intended: seed 123, 8,000 steps, four architectures, two objectives) |

Archive sizes and SHA-256 hashes are in [assets.json](assets.json). The published data archive matches the original prepared archive byte-for-byte. The checkpoint archive's release digest is recorded; its internal contents have not been independently checked after upload.

The checkpoint archive is optional for retraining and is not a complete training trajectory or a collection of every selected checkpoint. To regenerate other weights, run training using the exact packed input. External dataset and weight terms apply.

Download the data using the release links above, or run `python -m scripts.reproduce --download-original --phase verify` to fetch and verify the input automatically. See [REPRODUCE.md](../docs/REPRODUCE.md).

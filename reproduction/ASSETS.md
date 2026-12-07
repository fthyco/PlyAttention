# Reproduction assets

The exact original input and evidence are large external assets rather than Git blobs. A cleaned reproduction bundle has been prepared:

- Filename: `PlyAttention_Reproduction_Assets.zip`
- SHA-256: `2c266031cb755d14ca4e3936bcaae9641d432e9542587ad89c62e06c48e12af2`
- Contents: exact cloud-input ZIP; original final evidence ZIP; earlier individual scientific reports; all 24 position-level scratch test arrays; retained PCA samples and attention arrays; reference tables; manuscript and atlas LaTeX/figure sources; per-file checksum manifest.
- Exclusions: superseded planning notes, pasted terminal logs, duplicated consolidated report and flattened JSON leaf index. Raw full datasets and model checkpoints remain external.
- The bundle is prepared separately, not yet a GitHub release asset. Until it is archived, the original Actions artifacts are linked in [artifacts.json](artifacts.json), and are subject to expiration.

After obtaining the bundle, extract it and run the exact-input and evidence verification commands in [REPRODUCE.md](../docs/REPRODUCE.md). For a permanent GitHub release, subject to the dataset and pretrained-weight terms, the repository owner may publish the bundle using GitHub CLI:

```bash
gh release create reproduction-v1 /path/to/PlyAttention_Reproduction_Assets.zip \
  --repo fthyco/PlyAttention --target experiment \
  --title "PlyAttention reproduction assets v1" \
  --notes "Exact original packed input and scientific evidence; SHA-256 in reproduction/ASSETS.md."
```

Do not assume the release exists until the upload is confirmed. GitHub CLI requires authentication. The AGPL license applies to the repository code; external data and model terms remain separate.

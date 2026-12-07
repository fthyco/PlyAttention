# PlyAttention

**Move-conditioned contextual representations in chess transformers**

PlyAttention constructs a token for each legal move from its source square, destination square and promotion type, then lets that token retrieve its own context from the 64 encoded board squares via cross-attention. The contextualized move token is scored by a shared policy head.

Research implementation by Muhammad Fathy. The backbone and supporting code are derived from [Maia-3 / Chessformer](https://github.com/CSSLab/maia3) (Monroe et al., [Chessformer](https://arxiv.org/abs/2605.19091)). This is an independent research extension, not an official Maia-3 release.

## Repository layout

- [main](https://github.com/fthyco/PlyAttention/tree/main): model, public Python API, and regression tests.
- [experiment](https://github.com/fthyco/PlyAttention/tree/experiment): training, evaluation, baselines, diagnostics and reproduction instructions.

## Install and run

```bash
git clone https://github.com/fthyco/PlyAttention.git
cd PlyAttention
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

## Policy head

```python
import chess
import torch
from plyattention import PlyAttentionHead, legal_moves_to_actions, collate_legal_actions

board = chess.Board()
actions = collate_legal_actions([legal_moves_to_actions(board)])
head = PlyAttentionHead(d_model=256, num_heads=8).eval()
# Example encoder output, not a trained model.
B = torch.randn(1, 64, 256)
with torch.inference_mode():
    result = head(B, actions["src_sq"], actions["dst_sq"],
                  actions["promo_type"], actions["action_mask"],
                  return_details=True, return_attention=True)
print(result.policy_probs.shape)
print(result.attention_weights.shape)
```

`PlyAttentionModel` is the complete Chessformer-based model; `PlyAttentionHead` is the reusable move-conditioned policy head. `ActionToBoardCrossAttention` is the context block. The original `maia3` module paths and CAH class names remain internally available to preserve checkpoint compatibility and exact experimental provenance. Newly initialized weights are not a trained policy; official Maia-3 weights cannot supply a trained PlyAttention head. The scratch campaign trained the policy path only; its auxiliary WDL/ponder heads should not be interpreted as trained outputs.

## Provenance and license

Original experimental source: [fthyco/maia3 at 049fe516](https://github.com/fthyco/maia3/tree/049fe516d8bc30c278a68f269f60ac3b5647bbf4). The numerical model code is retained unchanged. See [LICENSE](LICENSE) (AGPL-3.0) and [NOTICE.md](NOTICE.md). For experiment replication see the experiment branch.

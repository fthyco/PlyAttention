# Attribution and provenance

PlyAttention (previously CAH / CF-CAH in experimental code) is the research extension by Muhammad Fathy. It uses the Maia-3 / Chessformer backbone and supporting code from CSSLab. The original AGPL-3.0 license is retained.

- Upstream: https://github.com/CSSLab/maia3
- Chessformer: Daniel Monroe, George Eilender, Philip Chalmers, Zhenwei Tang, and Ashton Anderson, "Chessformer: A Unified Architecture for Chess Modeling", ICLR 2026. https://openreview.net/forum?id=2ltBRzEHyd
- Migration source: https://github.com/fthyco/maia3/tree/049fe516d8bc30c278a68f269f60ac3b5647bbf4
- Original model identifiers and parameter/state-dict names are preserved deliberately. The public `plyattention` namespace aliases the original classes rather than rewriting the numerical implementation.

Datasets, pretrained weights and Stockfish are external resources governed by their own licenses; this repository does not relicense them.

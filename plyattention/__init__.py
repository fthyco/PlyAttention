"""Public API for PlyAttention; original class names remain checkpoint-compatible."""
from maia3.action_head_cah import CFCahPolicyHead as PlyAttentionHead
from maia3.action_to_board import ActionToBoardCrossAttention
from maia3.models_cf_cah import MAIA3CahModel as PlyAttentionModel
from maia3.actions import legal_moves_to_actions, collate_legal_actions
from maia3.model_registry import apply_model_config, resolve_model_spec

__all__ = ["PlyAttentionHead", "PlyAttentionModel", "ActionToBoardCrossAttention",
           "legal_moves_to_actions", "collate_legal_actions", "apply_model_config",
           "resolve_model_spec"]

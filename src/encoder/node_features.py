"""Owner: Person 2 (Part B). Node features = fixed entity-type vector + learnable embedding
(+ optional fixed text features of the entity name, Phase 3)."""
from typing import Optional

import torch
import torch.nn as nn


class NodeFeatures(nn.Module):
    def __init__(self, node_types: torch.Tensor, emb_dim: int = 64,
                 text_features: Optional[torch.Tensor] = None):
        super().__init__()
        self.register_buffer("types", node_types.float())              # [N, 8], not trained
        self.emb = nn.Embedding(node_types.size(0), emb_dim)           # [N, emb_dim], trained
        if text_features is not None:
            assert text_features.size(0) == node_types.size(0)
            self.register_buffer("text", text_features.float())        # [N, T], not trained
        else:
            self.text = None
        self.out_dim = node_types.size(1) + emb_dim + (0 if text_features is None else text_features.size(1))

    def forward(self, nodes: Optional[torch.Tensor] = None) -> torch.Tensor:   # -> [N or n, out_dim]
        parts = [self.types, self.emb.weight] + ([self.text] if self.text is not None else [])
        if nodes is not None:
            parts = [p[nodes] for p in parts]
        return torch.cat(parts, dim=-1)

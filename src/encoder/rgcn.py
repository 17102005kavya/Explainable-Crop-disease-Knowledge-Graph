"""Owner: Person 2 (Part B). R-GCN encoder (local branch)."""
import torch
import torch.nn as nn

from src.encoder.dropedge import drop_edges
from src.encoder.layers import MaskableRGCNConv


class RGCNEncoder(nn.Module):
    """Relation-aware GCN encoder (torch_geometric RGCNConv semantics, basis decomposition).

    forward(x, edge_index, edge_type, edge_weight=None) -> H of shape [N, out_dim]
    x: [N, in_dim] from NodeFeatures; edge_index [2, E]; edge_type [E] with ids 0..11 (inverse edges included).
    Supports 1, 2, or more layers, an optional linear skip connection H = M + W_skip(x),
    optional DropEdge (training only) and per-edge weights (used by the explainer).
    """

    def __init__(self, in_dim: int = 72, hidden_dim: int = 128, out_dim: int = 128,
                 num_relations: int = 12, num_bases: int = 4, dropout: float = 0.2,
                 num_layers: int = 2, skip_connection: bool = False, dropedge: float = 0.0,
                 num_base_relations: int = 6):
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        self.num_layers = num_layers
        self.skip_connection = skip_connection
        self.dropedge = float(dropedge)
        self.num_base_relations = num_base_relations

        if num_layers == 1:
            self.conv1 = MaskableRGCNConv(in_dim, out_dim, num_relations=num_relations, num_bases=num_bases)
            self.conv2 = None
            self.extra_convs = nn.ModuleList()
        else:
            self.conv1 = MaskableRGCNConv(in_dim, hidden_dim, num_relations=num_relations, num_bases=num_bases)
            self.extra_convs = nn.ModuleList([
                MaskableRGCNConv(hidden_dim, hidden_dim, num_relations=num_relations, num_bases=num_bases)
                for _ in range(num_layers - 2)
            ])
            self.conv2 = MaskableRGCNConv(hidden_dim, out_dim, num_relations=num_relations, num_bases=num_bases)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.skip_proj = nn.Linear(in_dim, out_dim) if skip_connection else None

    @property
    def num_hops(self) -> int:
        return self.num_layers

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor,
                edge_weight: torch.Tensor = None) -> torch.Tensor:
        if self.training and self.dropedge > 0:
            edge_index, edge_type, edge_weight = drop_edges(
                edge_index, edge_type, self.dropedge, num_base_relations=self.num_base_relations,
                num_nodes=x.size(0), edge_weight=edge_weight)
        if self.num_layers == 1:
            h = self.conv1(x, edge_index, edge_type, edge_weight)
        else:
            h = self.dropout(self.relu(self.conv1(x, edge_index, edge_type, edge_weight)))
            for conv in self.extra_convs:
                h = self.dropout(self.relu(conv(h, edge_index, edge_type, edge_weight)))
            h = self.conv2(h, edge_index, edge_type, edge_weight)

        if self.skip_proj is not None:
            h = h + self.skip_proj(x)
        return h

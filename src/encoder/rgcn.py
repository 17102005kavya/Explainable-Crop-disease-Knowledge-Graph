"""Owner: Person 2 (Part B). R-GCN encoder (see README interface contract)."""
import torch
import torch.nn as nn
from torch_geometric.nn import RGCNConv


class RGCNEncoder(nn.Module):
    """Relation-aware GCN encoder using torch_geometric.nn.RGCNConv with basis decomposition.

    forward(x, edge_index, edge_type) -> H of shape [N, out_dim]   (N = 11417, out_dim = 128)
    x: [N, in_dim] from NodeFeatures; edge_index [2, E]; edge_type [E] with ids 0..11 (inverse edges included).
    Supports 1, 2, or more layers and an optional linear skip connection H = M + W_skip(x).
    """

    def __init__(self, in_dim: int = 72, hidden_dim: int = 128, out_dim: int = 128,
                 num_relations: int = 12, num_bases: int = 4, dropout: float = 0.2,
                 num_layers: int = 2, skip_connection: bool = False):
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        self.num_layers = num_layers
        self.skip_connection = skip_connection

        if num_layers == 1:
            self.conv1 = RGCNConv(in_dim, out_dim, num_relations=num_relations, num_bases=num_bases)
            self.conv2 = None
            self.extra_convs = nn.ModuleList()
        else:
            self.conv1 = RGCNConv(in_dim, hidden_dim, num_relations=num_relations, num_bases=num_bases)
            self.extra_convs = nn.ModuleList([
                RGCNConv(hidden_dim, hidden_dim, num_relations=num_relations, num_bases=num_bases)
                for _ in range(num_layers - 2)
            ])
            self.conv2 = RGCNConv(hidden_dim, out_dim, num_relations=num_relations, num_bases=num_bases)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.skip_proj = nn.Linear(in_dim, out_dim) if skip_connection else None

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        if self.num_layers == 1:
            h = self.conv1(x, edge_index, edge_type)
        else:
            h = self.dropout(self.relu(self.conv1(x, edge_index, edge_type)))
            for conv in self.extra_convs:
                h = self.dropout(self.relu(conv(h, edge_index, edge_type)))
            h = self.conv2(h, edge_index, edge_type)

        if self.skip_proj is not None:
            h = h + self.skip_proj(x)
        return h


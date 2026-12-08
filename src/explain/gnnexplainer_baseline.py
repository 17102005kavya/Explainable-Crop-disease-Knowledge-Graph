"""PyG GNNExplainer on the same predictions and the same computation subgraphs (baseline).

The frozen VRGAE is wrapped as a regression model whose output is the score of (h, r, t).
torch_geometric.explain installs a learnable edge mask in every MessagePassing layer; our layers
(MaskableRGCNConv, RGATLayer, NonLocalAttentionBranch) read that mask, so GNNExplainer sees the real
model. Its directed-edge mask is aggregated per fact (max of the two directions) and the top-k facts
(k = b_size, or the size of our explanation for a size-matched comparison) form its explanation.
"""
import torch
from torch_geometric.explain import Explainer, GNNExplainer


class _Wrapped(torch.nn.Module):
    def __init__(self, model, sg, r: int):
        super().__init__()
        self.model, self.sg, self.r = model, sg, torch.tensor([r])

    def forward(self, x, edge_index, edge_type):
        H = self.model.encoder(x, edge_index, edge_type)
        if self.model.raw_emb_skip:
            x0 = self.model.node_features.emb.weight[self.sg.nodes]
            if self.model.raw_skip_proj is not None:
                x0 = self.model.raw_skip_proj(x0)
            H = H + x0
        _, mu, _ = self.model.latent(H)
        return self.model.decoder.score(mu, torch.tensor([self.sg.h]), self.r, torch.tensor([self.sg.t])).view(1, 1)


def gnnexplainer_fact_scores(scorer, epochs: int = 100, lr: float = 0.01, seed: int = 0) -> torch.Tensor:
    """Per-fact importance from GNNExplainer for one VRGAESubgraphScorer."""
    torch.manual_seed(seed)
    sg = scorer.sg
    model = _Wrapped(scorer.model, sg, int(scorer.r))
    model.eval()
    x = scorer.model.node_features(sg.nodes).detach()
    explainer = Explainer(model=model, algorithm=GNNExplainer(epochs=epochs, lr=lr),
                          explanation_type="model", edge_mask_type="object", node_mask_type=None,
                          model_config=dict(mode="regression", task_level="graph", return_type="raw"))
    exp = explainer(x, sg.edge_index, edge_type=sg.edge_type)
    mask = exp.edge_mask.detach().float()
    out = torch.zeros(scorer.num_facts)
    return out.scatter_reduce(0, sg.fact, mask, reduce="amax", include_self=False)


def top_k_facts(scores: torch.Tensor, k: int):
    k = min(int(k), scores.numel())
    if k <= 0:
        return []
    order = sorted(range(scores.numel()), key=lambda i: (-float(scores[i]), i))
    return order[:k]

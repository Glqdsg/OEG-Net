import math

import torch
from torch import nn

from frameworks_v2 import masked_neighbor_max


class HybridV3(nn.Module):
    def __init__(self, feature_count, cancer_count=16, hidden=64, center_kind="subgraph"):
        super().__init__()
        self.center_kind = center_kind
        self.base = nn.Linear(hidden, 1)
        self.expression = nn.Sequential(nn.Linear(2 * cancer_count, hidden), nn.ReLU())
        self.premax = nn.Linear(hidden, hidden)
        self.residual = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        if center_kind == "subgraph":
            self.node = nn.Linear(feature_count, hidden)
            self.degree = nn.Linear(1, hidden, bias=False)
            self.query = nn.Linear(hidden, hidden)
            self.key = nn.Linear(hidden, hidden)
            self.value = nn.Linear(hidden, hidden)
            self.distance = nn.Linear(1, 1, bias=False)
            self.norm = nn.LayerNorm(hidden)
        elif center_kind == "mlp":
            self.center_mlp = nn.Sequential(
                nn.Linear(feature_count, hidden), nn.ReLU(), nn.Linear(hidden, hidden),
            )
        else:
            raise ValueError("Unknown center kind")

    def subgraph_center(self, features, degree, neighbors, neighbor_valid, distance):
        nodes = self.node(features) + self.degree(degree.log1p().unsqueeze(-1))
        safe_neighbors = torch.where(neighbor_valid, neighbors, 0)
        local = torch.cat((nodes.unsqueeze(1), nodes[safe_neighbors]), dim=1)
        allowed = torch.cat((torch.ones_like(neighbor_valid[:, :1]), neighbor_valid), dim=1)
        safe_distance = torch.where(neighbor_valid, distance, 0)
        distances = torch.cat((torch.zeros_like(safe_distance[:, :1]), safe_distance), dim=1)
        scores = (self.query(nodes).unsqueeze(1) * self.key(local)).sum(-1) / math.sqrt(nodes.shape[-1])
        scores = scores + self.distance(distances.unsqueeze(-1)).squeeze(-1)
        weights = scores.masked_fill(~allowed, -torch.inf).softmax(dim=1)
        return self.norm(nodes + (self.value(local) * weights.unsqueeze(-1)).sum(dim=1))

    def forward(self, *, features, degree, neighbors, neighbor_valid, distance, pm, observed, edges):
        if self.center_kind == "subgraph":
            center = self.subgraph_center(features, degree, neighbors, neighbor_valid, distance)
        else:
            center = self.center_mlp(features)
        base = self.base(center).squeeze(-1)

        safe_pm = torch.where(observed, pm, 0)
        expression = self.expression(torch.cat((safe_pm, observed.to(pm.dtype)), dim=1))
        messages, present = masked_neighbor_max(
            self.premax(expression), observed.any(dim=1, keepdim=True), edges,
            expression.new_ones((edges.shape[1], 1)),
        )
        correction = self.residual(torch.cat((center, expression, messages), dim=1)).squeeze(-1)
        correction = torch.where(present.any(dim=1), correction, 0)
        return {"logits": base + correction, "base_logits": base, "residual_logits": correction}

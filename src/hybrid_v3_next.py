import torch

from hybrid_v3_ablations import AblationV3
from hybrid_v3_memory import HybridV3


ARMS = ("full", "mlp", "mask_only", "mean", "no_degree", "no_distance", "self_expression")


class ZeroContribution(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width

    def forward(self, value):
        return value.new_zeros((*value.shape[:-1], self.width))


class SelfExpressionV3(HybridV3):
    def forward(self, **batch):
        nodes = torch.arange(len(batch["pm"]), device=batch["pm"].device)
        return super().forward(**{**batch, "edges": torch.stack((nodes, nodes))})


class MeanV3(HybridV3):
    def forward(self, *, features, degree, neighbors, neighbor_valid, distance, pm, observed, edges):
        center = self.subgraph_center(features, degree, neighbors, neighbor_valid, distance)
        base = self.base(center).squeeze(-1)
        expression = self.expression(torch.cat((torch.where(observed, pm, 0), observed.to(pm.dtype)), dim=1))
        values = self.premax(expression)
        sender, receiver = edges
        usable = observed.any(dim=1)[sender]
        sender, receiver = sender[usable], receiver[usable]
        count = torch.bincount(receiver, minlength=len(values))
        messages = torch.cat([
            torch.zeros_like(block).index_add(0, receiver, block[sender])
            for block in values.split(8, dim=1)
        ], dim=1) / count.clamp_min(1).unsqueeze(1)
        delta = self.residual(torch.cat((center, expression, messages), dim=1)).squeeze(-1)
        delta = torch.where(count > 0, delta, 0)
        return {"logits": base + delta, "base_logits": base, "residual_logits": delta}


def make_model(features, arm):
    if arm == "mask_only":
        return AblationV3(features, arm)
    if arm == "mean":
        return MeanV3(features)
    if arm == "self_expression":
        return SelfExpressionV3(features)
    model = HybridV3(features, center_kind="mlp" if arm == "mlp" else "subgraph")
    if arm == "no_degree":
        model.degree = ZeroContribution(64)
    if arm == "no_distance":
        model.distance = ZeroContribution(1)
    return model

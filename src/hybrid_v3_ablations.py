import torch
from torch import nn

from hybrid_v3_memory import HybridV3, chunked_neighbor_max


ARMS = ("center_only", "center_capacity", "mask_only", "cap025")
RESIDUAL_CAP = 0.25


class AblationV3(HybridV3):
    def __init__(self, feature_count, arm, hidden=64):
        super().__init__(feature_count, hidden=hidden, center_kind="subgraph")
        if arm not in ARMS:
            raise ValueError("Unknown ablation")
        self.arm = arm
        self.full_parameter_count = sum(parameter.numel() for parameter in self.parameters())
        if arm in ("center_only", "center_capacity"):
            del self.expression, self.premax, self.residual
        if arm == "center_capacity":
            remaining = sum(parameter.numel() for parameter in self.parameters())
            width = max(1, round((self.full_parameter_count - remaining - 1) / (hidden + 2)))
            self.capacity_head = nn.Sequential(nn.Linear(hidden, width), nn.ReLU(), nn.Linear(width, 1))
            nn.init.zeros_(self.capacity_head[-1].weight)
            nn.init.zeros_(self.capacity_head[-1].bias)
            parameters = sum(parameter.numel() for parameter in self.parameters())
            if abs(parameters - self.full_parameter_count) / self.full_parameter_count > 0.05:
                raise ValueError("Active parameter budget outside 5%")

    def forward(self, *, features, degree, neighbors, neighbor_valid, distance, pm, observed, edges):
        center = self.subgraph_center(features, degree, neighbors, neighbor_valid, distance)
        base = self.base(center).squeeze(-1)
        if self.arm == "center_only":
            correction = torch.zeros_like(base)
        elif self.arm == "center_capacity":
            correction = self.capacity_head(center).squeeze(-1)
        else:
            safe_pm = torch.where(observed, pm, 0) if self.arm == "cap025" else torch.zeros_like(pm)
            expression = self.expression(torch.cat((safe_pm, observed.to(pm.dtype)), dim=1))
            messages, present = chunked_neighbor_max(
                self.premax(expression), observed.any(dim=1, keepdim=True), edges,
            )
            correction = self.residual(torch.cat((center, expression, messages), dim=1)).squeeze(-1)
            if self.arm == "cap025":
                correction = RESIDUAL_CAP * torch.tanh(correction / RESIDUAL_CAP)
            correction = torch.where(present.any(dim=1), correction, 0)
        return {"logits": base + correction, "base_logits": base, "residual_logits": correction}

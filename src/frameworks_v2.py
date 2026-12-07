import torch
from torch import nn

from frameworks import DriverRanker as OriginalRanker
from frameworks import FRAMEWORKS as ORIGINAL_FRAMEWORKS
from frameworks import neighbor_mean


FRAMEWORKS = ORIGINAL_FRAMEWORKS + ("relation_transformer", "dynamic_graph", "decision_fusion")


def masked_neighbor_max(values, observed, edges, edge_weights):
    sender, receiver = edges
    messages = (values[sender] * edge_weights).masked_fill(~observed[sender], -torch.inf)
    maximum = torch.full_like(values, -torch.inf).scatter_reduce(
        0, receiver[:, None].expand_as(messages), messages, reduce="amax", include_self=True
    )
    present = torch.isfinite(maximum)
    return torch.where(present, maximum, torch.zeros_like(maximum)), present


class RelationRanker(OriginalRanker):
    def __init__(self, framework, features, cancers, relations, hidden):
        super().__init__("context", features, cancers, relations, hidden)
        self.framework = framework
        if framework == "relation_transformer":
            del self.gates
            self.token_type = nn.Embedding(relations + 2, hidden)
            self.transformer = nn.TransformerEncoderLayer(
                hidden, nhead=4, dim_feedforward=hidden * 2,
                dropout=0.0, batch_first=True,
            )
        if framework == "dynamic_graph":
            self.pre_transform = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(relations)])
            self.edge_gates = nn.ModuleList([
                nn.Sequential(nn.Linear(hidden * 2, hidden), nn.Tanh(), nn.Linear(hidden, 1))
                for _ in range(relations)
            ])
        if framework == "decision_fusion":
            del self.readout
            self.expert_scores = nn.ModuleList([nn.Linear(hidden, 1) for _ in range(relations)])

    def forward(self, batch):
        valid = batch["valid"]
        values = torch.where(valid, batch["pm"], torch.zeros_like(batch["pm"]))
        context = self.expression(torch.cat((values, valid.to(values.dtype)), dim=1))
        center = self.center(batch["features"])
        own_available = valid.any(dim=1, keepdim=True)
        messages, logits, availability = [], [], []
        for index, edges in enumerate(batch["edges"]):
            if self.framework == "dynamic_graph":
                sender, receiver = edges
                weights = self.edge_gates[index](torch.cat((context[sender], context[receiver]), dim=1)).sigmoid()
                weights = weights * own_available[sender]
                transformed = self.pre_transform[index](context)
                propagated, present = masked_neighbor_max(transformed, own_available, edges, weights)
                available = present.any(dim=1, keepdim=True)
            else:
                propagated, present = neighbor_mean(context, own_available.expand_as(context), edges)
                available = present.any(dim=1, keepdim=True)
            messages.append(self.message[index](torch.cat((context, propagated), dim=1)))
            availability.append(available)
            if self.framework != "relation_transformer":
                logits.append(self.gates[index](torch.cat((center, context, propagated), dim=1)))
        allowed = torch.cat(availability, dim=1)
        center_score = self.center_score(center).squeeze(-1)
        if self.framework == "relation_transformer":
            tokens = torch.stack([center, context] + messages, dim=1)
            tokens = tokens + self.token_type(torch.arange(tokens.shape[1], device=tokens.device))[None]
            token_allowed = torch.cat((torch.ones_like(own_available), own_available, allowed), dim=1)
            fused = self.transformer(tokens, src_key_padding_mask=~token_allowed)[:, 0]
            delta = self.readout(fused).squeeze(-1)
        else:
            weights = torch.cat(logits, dim=1).masked_fill(~allowed, -1e9).softmax(dim=1) * allowed
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
            if self.framework == "decision_fusion":
                scores = torch.cat([head(message) for head, message in zip(self.expert_scores, messages)], dim=1)
                delta = (weights * scores).sum(dim=1)
            else:
                fused = (torch.stack(messages, dim=1) * weights.unsqueeze(-1)).sum(dim=1)
                delta = self.readout(fused).squeeze(-1)
        return center_score + delta * allowed.any(dim=1)


def DriverRanker(framework, features, cancers, relations, hidden=64):
    if framework in ORIGINAL_FRAMEWORKS:
        return OriginalRanker(framework, features, cancers, relations, hidden)
    if framework not in FRAMEWORKS:
        raise ValueError("Unknown framework")
    return RelationRanker(framework, features, cancers, relations, hidden)

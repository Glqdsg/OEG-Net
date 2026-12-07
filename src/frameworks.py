import torch
from torch import nn


FRAMEWORKS = ("context", "heterogeneity", "availability")


def neighbor_mean(values, observed, edges):
    sender, receiver = edges
    totals = torch.zeros_like(values).index_add(0, receiver, (values * observed)[sender])
    counts = torch.zeros_like(values).index_add(0, receiver, observed.to(values.dtype)[sender])
    return totals / counts.clamp_min(1), counts > 0


class DriverRanker(nn.Module):
    def __init__(self, framework, features, cancers, relations, hidden=64):
        super().__init__()
        if framework not in FRAMEWORKS:
            raise ValueError("Unknown framework")
        self.framework = framework
        self.relations = relations
        self.center = nn.Sequential(nn.Linear(features, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.center_score = nn.Linear(hidden, 1)
        if framework != "heterogeneity":
            self.expression = nn.Sequential(nn.Linear(cancers * 2, hidden), nn.ReLU())
        self.message = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
            for _ in range(relations)
        ])
        self.gates = nn.ModuleList([nn.Linear(hidden * 3, 1) for _ in range(relations)])
        self.readout = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1, bias=False))
        if framework == "heterogeneity":
            self.sample_encoder = nn.Sequential(nn.Linear(2, hidden), nn.Tanh())
            self.sample_attention = nn.Linear(hidden, 1)
            self.cancer_embedding = nn.Embedding(cancers, hidden)
            self.sample_projection = nn.Linear(hidden + cancers, hidden)
        if framework == "availability":
            self.support_encoder = nn.Sequential(nn.Linear(cancers * 2, hidden), nn.ReLU())
            self.availability_gates = nn.ModuleList([nn.Linear(hidden, 1) for _ in range(relations)])

    def forward(self, batch):
        features, values, valid = batch["features"], batch["pm"], batch["valid"]
        safe_values = torch.where(valid, values, torch.zeros_like(values))
        if self.framework == "heterogeneity":
            samples = batch["samples"]
            sample_valid = batch["sample_valid"] & valid[:, batch["sample_cancer"]]
            safe_samples = torch.where(sample_valid, samples, torch.zeros_like(samples))
            tokens = self.sample_encoder(torch.stack((safe_samples, sample_valid.to(samples.dtype)), dim=-1))
            tokens = tokens + self.cancer_embedding(batch["sample_cancer"])[None, :, :]
            scores = self.sample_attention(tokens).squeeze(-1).masked_fill(~sample_valid, -1e9)
            weights = scores.softmax(dim=1) * sample_valid
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
            pooled = (tokens * weights.unsqueeze(-1)).sum(dim=1)
            context = self.sample_projection(torch.cat((pooled, valid.to(values.dtype)), dim=1))
        else:
            context = self.expression(torch.cat((safe_values, valid.to(values.dtype)), dim=1))
        center = self.center(features)
        own_available = valid.any(dim=1, keepdim=True)
        support_embedding = None
        if self.framework == "availability":
            support = torch.where(valid, batch["support"], torch.zeros_like(batch["support"]))
            support_embedding = self.support_encoder(torch.cat((support.log1p(), valid.to(values.dtype)), dim=1))
        messages, logits, availability = [], [], []
        for index, edges in enumerate(batch["edges"]):
            propagated, present = neighbor_mean(context, own_available.expand_as(context), edges)
            available = present.any(dim=1, keepdim=True)
            message = self.message[index](torch.cat((context, propagated), dim=1))
            gate = self.gates[index](torch.cat((center, context, propagated), dim=1))
            if support_embedding is not None:
                neighbor_support, _ = neighbor_mean(
                    support_embedding, own_available.expand_as(support_embedding), edges
                )
                gate = gate + self.availability_gates[index](neighbor_support)
            messages.append(message)
            logits.append(gate)
            availability.append(available)
        allowed = torch.cat(availability, dim=1)
        weights = torch.cat(logits, dim=1).masked_fill(~allowed, -1e9).softmax(dim=1) * allowed
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
        fused = (torch.stack(messages, dim=1) * weights.unsqueeze(-1)).sum(dim=1)
        delta = self.readout(fused).squeeze(-1) * allowed.any(dim=1)
        return self.center_score(center).squeeze(-1) + delta

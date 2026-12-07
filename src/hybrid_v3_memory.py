import torch
from torch.utils.checkpoint import checkpoint

from frameworks_v2 import masked_neighbor_max
from hybrid_v3 import HybridV3 as FullWidthHybridV3


def chunked_neighbor_max(values, observed, edges, width=8):
    edge_weights = values.new_ones((edges.shape[1], 1))

    def reduce_columns(columns):
        return masked_neighbor_max(columns, observed, edges, edge_weights)

    blocks, masks = [], []
    for columns in values.split(width, dim=1):
        if torch.is_grad_enabled() and columns.requires_grad:
            block, mask = checkpoint(reduce_columns, columns, use_reentrant=False, preserve_rng_state=False)
        else:
            block, mask = reduce_columns(columns)
        blocks.append(block)
        masks.append(mask)
    return torch.cat(blocks, dim=1), torch.cat(masks, dim=1)


class HybridV3(FullWidthHybridV3):
    def forward(self, *, features, degree, neighbors, neighbor_valid, distance, pm, observed, edges):
        if self.center_kind == "subgraph":
            center = self.subgraph_center(features, degree, neighbors, neighbor_valid, distance)
        else:
            center = self.center_mlp(features)
        base = self.base(center).squeeze(-1)
        safe_pm = torch.where(observed, pm, 0)
        expression = self.expression(torch.cat((safe_pm, observed.to(pm.dtype)), dim=1))
        messages, present = chunked_neighbor_max(
            self.premax(expression), observed.any(dim=1, keepdim=True), edges,
        )
        correction = self.residual(torch.cat((center, expression, messages), dim=1)).squeeze(-1)
        correction = torch.where(present.any(dim=1), correction, 0)
        return {"logits": base + correction, "base_logits": base, "residual_logits": correction}

"""Synthetic CPU engineering check, not a scientific evaluation."""
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
from hybrid_v3_next import make_model

torch.manual_seed(0)
torch.set_num_threads(2)
model = make_model(64, 'no_degree').eval()
assert sum(p.numel() for p in model.parameters()) == 35523
# Make the residual candidate nonzero for a meaningful fallback test.
with torch.no_grad():
    model.residual[-1].bias.fill_(1.0)

n = 4
b = dict(features=torch.randn(n,64), degree=torch.tensor([1.,1.,1.,1.]),
         neighbors=torch.tensor([[1,0],[0,0],[3,0],[2,0]]),
         neighbor_valid=torch.tensor([[True,False]]*n),
         distance=torch.tensor([[1.,0.]]*n), pm=torch.randn(n,16),
         observed=torch.ones(n,16,dtype=torch.bool),
         edges=torch.tensor([[0,1,2,3],[1,0,3,2]]))
with torch.no_grad():
    a = model(**b)
    assert all(v.shape == (n,) and torch.isfinite(v).all() for v in a.values())
    assert torch.any(a['residual_logits'] != 0)
    absent = model(**{**b, 'observed': torch.zeros_like(b['observed'])})
    assert torch.equal(absent['base_logits'], a['base_logits'])
    assert torch.equal(absent['logits'], a['base_logits'])
    assert torch.count_nonzero(absent['residual_logits']) == 0
    alt = model(**{**b, 'neighbors': torch.tensor([[1,2],[0,3],[3,1],[2,1]])})
    assert torch.equal(alt['logits'], a['logits'])
print('PASS: synthetic CPU only; 35523 parameters; invalid slots ignored; exact no-sender fallback.')

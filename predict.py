"""Score an aligned graph with a supplied accepted-model state dictionary."""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch
ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from model import build_model
from run_hybrid_v3_joint_ablation import load_batch

p = argparse.ArgumentParser()
for key in ('graph', 'expression', 'ppi', 'checkpoint', 'output'):
    p.add_argument('--' + key, type=Path, required=True)
p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
a = p.parse_args()
batch = load_batch(a.graph, a.expression, a.ppi, a.device)
model = build_model(batch['features'].shape[1]).to(a.device).eval()
model.load_state_dict(torch.load(a.checkpoint, map_location=a.device, weights_only=True))
with torch.no_grad():
    scores = {k: v.cpu().numpy() for k, v in model(**batch).items()}
with a.output.open('xb') as stream:
    np.savez_compressed(stream, **scores)
print(a.output)

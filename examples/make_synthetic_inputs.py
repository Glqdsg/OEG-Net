"""Create tiny, explicitly synthetic inputs for the accepted preflight CLI."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=False)
rng = np.random.default_rng(0)
n = 12
walks = np.stack((np.arange(n), np.roll(np.arange(n), 1)), axis=1)[:, None, :]
spatial = np.tile(np.array([[0, 1], [1, 0]], dtype=np.float32), (n, 1, 1, 1, 1))
np.savez(a.output / 'graph.npz', features=rng.normal(size=(n, 64)).astype(np.float32),
         degree=np.ones((n, 1), np.float32), neighbors=walks, spatial=spatial)
np.savez(a.output / 'expression.npz', values=rng.uniform(size=(n, 16)).astype(np.float32),
         mask=np.ones((n, 16), dtype=bool))
edges = np.array([(i, (i + 1) % n) for i in range(n)] + [((i + 1) % n, i) for i in range(n)])
np.savez(a.output / 'ppi.npz', edge_index=edges)
np.savez(a.output / 'roles.npz', fit_ids=np.arange(8), fit_labels=np.arange(8) % 2,
         select_ids=np.arange(8, n), select_labels=np.arange(8, n) % 2)
hashes = {k: hashlib.sha256((a.output / (k + '.npz')).read_bytes()).hexdigest()
          for k in ('graph', 'expression', 'ppi', 'roles')}
(a.output / 'admission.json').write_text(json.dumps(dict(status='V3_DEVELOPMENT_ADMITTED',
    development_roles_authorized=True, input_sha256=hashes, synthetic_only=True), indent=2))
print('Synthetic engineering inputs only:', a.output)

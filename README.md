# OEG-Net

Code for **Neighbourhood expression residual learning for cancer driver gene prioritization with incomplete observations**.

The model combines a local structural base score with a residual derived from eligible-neighbour expression. Expression values are coupled to observation indicators. Nodes without eligible senders receive an exactly zero expression residual.

## Install and check

Python 3.10–3.12; reference PyTorch 2.6.0. Use the appropriate official PyTorch CUDA build for your GPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python smoke_synthetic.py
```

The default `build_model(64)` in `model.py` instantiates the accepted `make_model(64, 'no_degree')` arm with **35,523 parameters**. The internal arm name `full` refers to an earlier degree-encoding variant; it is **not** the final model. `scripts/run_hybrid_v3_joint_ablation.py --arm full` uses the accepted no-degree model internally. This historical CLI naming is preserved to keep the accepted implementation unchanged.

## Complete synthetic forward/backward preflight

```bash
python examples/make_synthetic_inputs.py --output data/synthetic
PYTHONPATH=src python scripts/run_hybrid_v3_joint_ablation.py   --graph data/synthetic/graph.npz --expression data/synthetic/expression.npz   --ppi data/synthetic/ppi.npz --roles data/synthetic/roles.npz   --admission data/synthetic/admission.json --arm full --seed 54   --device cpu --mode preflight --output output/synthetic-preflight
```

This runs a synthetic backward check with **0 optimizer updates and 0 real fits**. It verifies implementation behavior, not full-graph GPU admission or scientific performance.

## Training with your prepared development inputs

| File | Required arrays |
|---|---|
| `graph.npz` | `features` N×64, `degree` N×1, `neighbors` N×G×K (centre at index 0), `spatial` N×G×1×K×K |
| `expression.npz` | `values` N×16, `mask` N×16 boolean; mask denotes valid measurements |
| `ppi.npz` | `edge_index` M×2 integer pairs, both directions, no self-edges |
| `roles.npz` | `fit_ids`, `fit_labels`, `select_ids`, `select_labels`; disjoint IDs and binary labels |

All files must share exactly the same gene order. Padded neighbour slots are excluded using the spatial validity convention; expression is cleared before encoding where `mask=false`. Data preparation, labels and original research checkpoints are not bundled.

The accepted runner also takes a JSON input-identity declaration: `status="V3_DEVELOPMENT_ADMITTED"`, `development_roles_authorized=true`, and `input_sha256` mapping the four file names (`graph`, `expression`, `ppi`, `roles`) to their SHA256 digests. For real data, create this declaration only after establishing your gene alignment and disjoint development roles; the synthetic example illustrates its format.

Run the above preflight on the real inputs and target device first. For training use the same command with `--mode fit`, a fresh output directory and the appropriate `--device`. The preserved recipe uses seed 54 (also supports fixed seeds 55/56), Adam at 0.001, binary cross-entropy with logits, a 100-epoch minimum, a 500-epoch cap and patience 20, selecting by development PR-AUC. Outputs include `best.pt`, `epochs.jsonl`, `select_predictions.npz` and `COMPLETE.json`. Scores from the checkpoint-selection fold remain development results.

```bash
python predict.py --graph data/graph.npz --expression data/expression.npz   --ppi data/ppi.npz --checkpoint output/fold0/best.pt --output output/logits.npz
```

`predict.py` returns logits, base logits and expression-residual logits in gene order. Apply sigmoid for probabilities; ranking is unchanged.

## Implementation

- `src/hybrid_v3_next.py`: accepted factory and fixed ablation variants.
- `src/hybrid_v3_memory.py`: exact chunked max aggregation and no-sender fallback.
- `src/hybrid_v3.py`: structural and expression encoders.
- `src/frameworks*.py`, `src/hybrid_v3_ablations.py`: dependencies and comparison models.
- `scripts/run_hybrid_v3_joint_ablation.py`: accepted training/preflight implementation.
- `scripts/run_framework_v2.py`: shared data/metric utilities, including trapezoidal PR-AUC and average precision as separate metrics.
- `SOURCE_PROVENANCE.json`: hashes of the unchanged accepted source copies.

No new license is assigned to this project code in this release. The accompanying manuscript supplies the scientific context; this repository contains source code and synthetic examples rather than raw patient data or evaluation labels.

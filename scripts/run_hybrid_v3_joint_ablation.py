import argparse
import json
from pathlib import Path

import numpy as np
import torch

from run_framework_v2 import metrics, sha
from hybrid_v3_next import ZeroContribution, make_model


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_batch(graph, expression, ppi, device):
    with np.load(graph, allow_pickle=False) as archive:
        features, degree, walks, spatial = (archive[key] for key in ("features", "degree", "neighbors", "spatial"))
    size = len(features)
    require(features.ndim == 2 and np.isfinite(features).all(), "Invalid features")
    require(degree.shape == (size, 1) and np.isfinite(degree).all() and (degree >= 0).all(), "Invalid degree")
    require(walks.ndim == 3 and walks.shape[0] == size and walks.shape[2] > 1, "Invalid walk shape")
    require(walks.dtype.kind in "iu" and (walks[:, :, 0] == np.arange(size)[:, None]).all(), "Walk centers differ")
    width = walks.shape[2]
    require(spatial.shape == (*walks.shape[:2], 1, width, width), "Invalid spatial shape")
    distance = spatial[:, :, 0, 0, 1:].reshape(size, -1)
    valid = (distance >= 0) & ~np.all(spatial[:, :, 0, 1:, :] == -1, axis=-1).reshape(size, -1)
    neighbors = walks[:, :, 1:].reshape(size, -1)
    require(np.isfinite(distance[valid]).all() and ((neighbors[valid] >= 0) & (neighbors[valid] < size)).all(),
            "Invalid neighbor IDs or distances")
    with np.load(expression, allow_pickle=False) as archive:
        pm, observed = archive["values"], archive["mask"]
    require(pm.shape == observed.shape == (size, 16) and np.isin(observed, (0, 1)).all(), "Invalid PM16 axes/mask")
    observed = observed.astype(bool)
    require(np.isfinite(pm[observed]).all(), "Nonfinite observed expression")
    with np.load(ppi, allow_pickle=False) as archive:
        edges = archive["edge_index"]
    require(edges.ndim == 2 and edges.shape[1] == 2 and edges.dtype.kind in "iu"
            and ((edges >= 0) & (edges < size)).all() and (edges[:, 0] != edges[:, 1]).all(), "Invalid PPI")
    return {
        "features": torch.as_tensor(features, dtype=torch.float32, device=device),
        "degree": torch.as_tensor(degree[:, 0], dtype=torch.float32, device=device),
        "neighbors": torch.as_tensor(neighbors, dtype=torch.long, device=device),
        "neighbor_valid": torch.as_tensor(valid, device=device),
        "distance": torch.as_tensor(distance, dtype=torch.float32, device=device),
        "pm": torch.as_tensor(np.where(observed, pm, 0), dtype=torch.float32, device=device),
        "observed": torch.as_tensor(observed, device=device),
        "edges": torch.as_tensor(edges.T.copy(), dtype=torch.long, device=device),
    }


MIN_EPOCHS = 100
PATIENCE = 20
MAX_EPOCHS = 500


def should_stop(epoch, best_epoch):
    return epoch + 1 >= MIN_EPOCHS and epoch - best_epoch >= PATIENCE


def hide_mask_channels(module, inputs):
    values, mask = inputs[0].chunk(2, dim=1)
    return (torch.cat((values, torch.zeros_like(mask)), dim=1),)


def main():
    parser = argparse.ArgumentParser()
    for key in ("graph", "expression", "ppi", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--roles", type=Path)
    parser.add_argument("--admission", type=Path)
    parser.add_argument("--arm", choices=("full",), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--mode", choices=("inspect", "preflight", "fit"), default="inspect")
    parser.add_argument("--seed", type=int, choices=(54, 55, 56), required=True)
    args = parser.parse_args()
    require(args.mode != "inspect" or args.device == "cpu", "Inspection is CPU-only")
    identities = {key: sha(getattr(args, key)) for key in ("graph", "expression", "ppi")}
    if args.mode != "inspect":
        require(args.admission and args.roles, "Approved development release required")
        approval = json.loads(args.admission.read_text())
        require(approval.get("status") == "V3_DEVELOPMENT_ADMITTED"
                and approval.get("development_roles_authorized") is True
                and approval.get("input_sha256") == {**identities, "roles": sha(args.roles)},
                "Development admission or hashes do not match")
    batch = load_batch(args.graph, args.expression, args.ppi, args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"mode": args.mode, "input_sha256": identities, "arm": args.arm, "seed": args.seed,
              "nodes": len(batch["features"]), "directed_edges": batch["edges"].shape[1],
              "neighbor_slots": batch["neighbors"].shape[1],
              "valid_pm_slots": int(batch["observed"].sum()), "real_fits": 0}
    if args.mode == "inspect":
        (args.output / "COMPLETE.json").write_text(json.dumps(report, indent=2))
        return
    with np.load(args.roles, allow_pickle=False) as archive:
        keys = {"fit_ids", "fit_labels", "select_ids", "select_labels"}
        require(set(archive.files) == keys, "Use only the approved development role export")
        fit, fit_labels, select, select_labels = (archive[key] for key in ("fit_ids", "fit_labels", "select_ids", "select_labels"))
    for ids, labels in ((fit, fit_labels), (select, select_labels)):
        require(ids.ndim == 1 and ids.dtype.kind in "iu" and len(np.unique(ids)) == len(ids)
                and ((ids >= 0) & (ids < len(batch["features"]))).all()
                and labels.shape == ids.shape and set(labels) == {0, 1}, "Invalid role payload")
    require(not np.intersect1d(fit, select).size, "FIT/SELECT overlap")
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    model = make_model(batch["features"].shape[1], "no_degree").to(args.device)
    scale = 1.0
    report["residual_scale"] = scale
    targets = torch.as_tensor(fit_labels, dtype=torch.float32, device=args.device)
    fit_index = torch.as_tensor(fit, dtype=torch.long, device=args.device)
    report.update(parameters=sum(parameter.numel() for parameter in model.parameters()),
                  roles_sha256=sha(args.roles), admission_sha256=sha(args.admission),
                  full_reference_parameters=getattr(model, "full_parameter_count", None))
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
    best, best_epoch = -1.0, -1
    def logits_for_batch():
        outputs = model(**batch)
        return outputs["base_logits"] + scale * outputs["residual_logits"]

    for epoch in range(1 if args.mode == "preflight" else MAX_EPOCHS):
        optimizer.zero_grad()
        logits = logits_for_batch()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[fit_index], targets)
        require(torch.isfinite(loss).item(), "Nonfinite loss")
        loss.backward()
        require(all(parameter.grad is not None and torch.isfinite(parameter.grad).all().item()
                    for parameter in model.parameters()), "Missing or nonfinite gradients")
        if args.mode == "preflight":
            break
        optimizer.step()
        with torch.no_grad():
            all_scores = logits_for_batch().cpu().numpy()
            scores = all_scores[select]
        require(np.isfinite(all_scores).all(), "Nonfinite evaluation logits")
        fit_measured = metrics(fit_labels, all_scores[fit])
        measured = metrics(select_labels, scores)
        with (args.output / "epochs.jsonl").open("a") as stream:
            stream.write(json.dumps({"epoch": epoch, "loss": loss.item(), **measured, "fit": fit_measured,
                                     "select_logit_mean": float(scores.mean()), "select_logit_std": float(scores.std())}) + "\n")
        score = measured["pr_auc_trapezoid"]
        if score > best:
            best, best_epoch = score, epoch
            report["select"] = measured
            torch.save(model.state_dict(), args.output / "best.pt")
            np.savez(args.output / "select_predictions.npz", ids=select, labels=select_labels, scores=scores)
        if should_stop(epoch, best_epoch):
            break
    if args.device == "cuda":
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    report.update(best_epoch=best_epoch, epochs_completed=epoch + 1,
                  min_epochs=MIN_EPOCHS, patience=PATIENCE, max_epochs=MAX_EPOCHS, real_fits=int(args.mode == "fit"),
                  files={path.name: sha(path) for path in args.output.iterdir() if path.is_file()})
    temporary = args.output / "COMPLETE.tmp"
    temporary.write_text(json.dumps(report, indent=2))
    temporary.replace(args.output / "COMPLETE.json")


if __name__ == "__main__":
    main()

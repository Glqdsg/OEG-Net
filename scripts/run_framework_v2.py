import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, auc, precision_recall_curve, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frameworks_v2 import DriverRanker, FRAMEWORKS


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_data(path, device):
    with np.load(path, allow_pickle=False) as archive:
        expected = {
            "features", "pm", "valid", "support", "samples", "sample_valid", "sample_cancer",
            "gene_names", "cancer_axis", "edges_ppi", "edges_pathway",
            "fit_ids", "fit_labels", "select_ids", "select_labels",
        }
        if set(archive.files) != expected:
            raise ValueError("Use the documented minimal development-only NPZ schema")
        arrays = {key: archive[key] for key in expected}
    size, cancers = arrays["pm"].shape
    if arrays["features"].ndim != 2 or len(arrays["features"]) != size:
        raise ValueError("Feature axis")
    if len(set(arrays["gene_names"])) != size or len(arrays["gene_names"]) != size:
        raise ValueError("Gene axis")
    if len(set(arrays["cancer_axis"])) != cancers or len(arrays["cancer_axis"]) != cancers:
        raise ValueError("Cancer axis")
    for name in ("valid", "support"):
        if arrays[name].shape != (size, cancers):
            raise ValueError(name + " shape")
    for name in ("valid", "sample_valid"):
        if arrays[name].dtype != bool:
            raise ValueError(name + " must be bool")
    if arrays["samples"].ndim != 2 or arrays["samples"].shape[0] != size:
        raise ValueError("Sample shape")
    if arrays["samples"].shape != arrays["sample_valid"].shape:
        raise ValueError("Sample mask")
    sample_cancer = arrays["sample_cancer"]
    if sample_cancer.shape != (arrays["samples"].shape[1],) or sample_cancer.dtype.kind not in "iu":
        raise ValueError("Sample cancer axis")
    if np.any((sample_cancer < 0) | (sample_cancer >= cancers)):
        raise ValueError("Sample cancer range")
    if not np.all(np.isfinite(arrays["features"])):
        raise ValueError("Nonfinite features")
    for value, mask in (("pm", "valid"), ("samples", "sample_valid")):
        if not np.all(np.isfinite(arrays[value][arrays[mask]])):
            raise ValueError("Nonfinite observed input")
        arrays[value] = np.where(arrays[mask], arrays[value], 0)
    if arrays["support"].dtype.kind not in "iu" or np.any(arrays["support"] < 0):
        raise ValueError("Support must be nonnegative integers")
    if not np.array_equal(arrays["valid"], arrays["support"] >= 2):
        raise ValueError("Support/valid mismatch")
    edges = []
    for name in ("edges_ppi", "edges_pathway"):
        edge = arrays[name]
        if edge.ndim != 2 or edge.shape[0] != 2 or edge.dtype.kind not in "iu":
            raise ValueError("Edge format")
        if np.any((edge < 0) | (edge >= size)) or np.any(edge[0] == edge[1]):
            raise ValueError("Edge range/self-loop")
        codes = np.sort(edge[0] * size + edge[1])
        if len(np.unique(codes)) != len(codes) or not np.array_equal(codes, np.sort(edge[1] * size + edge[0])):
            raise ValueError("Edges must be unique and symmetric")
        edges.append(torch.tensor(edge, dtype=torch.long, device=device))
    for role in ("fit", "select"):
        ids, labels = arrays[role + "_ids"], arrays[role + "_labels"]
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids):
            raise ValueError("Role IDs")
        if np.any((ids < 0) | (ids >= size)) or labels.shape != ids.shape or set(labels) != {0, 1}:
            raise ValueError("Role requires valid IDs and both binary classes")
    if np.intersect1d(arrays["fit_ids"], arrays["select_ids"]).size:
        raise ValueError("FIT/SELECT overlap")
    batch = {name: torch.tensor(arrays[name], dtype=torch.float32, device=device)
             for name in ("features", "pm", "support", "samples")}
    batch.update({name: torch.tensor(arrays[name], dtype=torch.bool, device=device)
                  for name in ("valid", "sample_valid")})
    batch["sample_cancer"] = torch.tensor(sample_cancer, dtype=torch.long, device=device)
    batch["edges"] = edges
    return batch, arrays


def metrics(labels, scores):
    precision, recall, _ = precision_recall_curve(labels, scores)
    result = {"pr_auc_trapezoid": float(auc(recall, precision)),
              "average_precision": float(average_precision_score(labels, scores)),
              "auroc": float(roc_auc_score(labels, scores)), "n": len(labels),
              "positive": int(sum(labels)), "negative": int(len(labels) - sum(labels))}
    order = np.argsort(-scores, kind="stable")
    for count in (20, 50, 100):
        result[f"p_at_{count}"] = float(np.mean(labels[order[:count]])) if len(labels) >= count else None
    return result


def intervene(batch, condition, seed):
    changed = {name: value.clone() if torch.is_tensor(value) else list(value) for name, value in batch.items()}
    if condition == "expression_block":
        available = torch.where(batch["valid"].any(dim=0))[0].cpu().tolist()
        ordered = sorted(available, key=lambda col: hashlib.sha256(f"{seed}|{col}".encode()).hexdigest())
        columns = ordered[:max(1, len(ordered) // 4)]
        for name in ("pm", "valid", "support"):
            changed[name][:, columns] = 0
        sample_mask = torch.zeros_like(batch["sample_cancer"], dtype=torch.bool)
        for column in columns:
            sample_mask |= batch["sample_cancer"] == column
        changed["samples"][:, sample_mask] = 0
        changed["sample_valid"][:, sample_mask] = False
    if condition == "pathway_absent":
        changed["edges"][1] = batch["edges"][1][:, :0]
    return changed


def run(args):
    config = json.loads(Path(args.config).read_text())
    if not args.synthetic:
        admission = json.loads(Path(args.admission).read_text())
        if admission.get("status") not in ("QUALIFIED_SYNTHETIC_MISSINGNESS_ONLY", "QUALIFIED_REAL_RELIABILITY"):
            raise ValueError("Provenance admission remains blocked")
        if admission.get("data_sha256") != sha(args.data) or admission.get("config_sha256") != sha(args.config):
            raise ValueError("Admission must bind exact data and screening config")
        if not admission.get("development_roles_authorized") or not admission.get("sample_axis_verified"):
            raise ValueError("Development roles and real sample axis require qualification")
    if args.device != "cpu" and not torch.cuda.is_available():
        raise ValueError("Requested CUDA is unavailable")
    torch.set_num_threads(config["cpu_threads"])
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    batch, arrays = load_data(args.data, device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    metadata = {"data_sha256": sha(args.data), "config_sha256": sha(args.config),
                "framework": config["framework"], "device": str(device), "synthetic": args.synthetic,
                "torch": torch.__version__, "config": config}
    (output / "RUN.json").write_text(json.dumps(metadata, indent=2))
    try:
        model = DriverRanker(config["framework"], batch["features"].shape[1], batch["pm"].shape[1],
                             len(batch["edges"]), config["hidden"]).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
        fit_ids = torch.tensor(arrays["fit_ids"], dtype=torch.long, device=device)
        targets = torch.tensor(arrays["fit_labels"], dtype=torch.float32, device=device)
        select_ids = arrays["select_ids"]
        best, stale = -1.0, 0
        with (output / "epochs.jsonl").open("x") as stream:
            for epoch in range(config["epochs"]):
                model.train()
                optimizer.zero_grad()
                logits = model(batch)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[fit_ids], targets)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite loss")
                loss.backward()
                optimizer.step()
                model.eval()
                with torch.no_grad():
                    scores = model(batch).sigmoid().cpu().numpy()[select_ids]
                score = metrics(arrays["select_labels"], scores)["pr_auc_trapezoid"]
                stream.write(json.dumps({"epoch": epoch, "loss": loss.item(), "select_pr_auc": score}) + "\n")
                stream.flush()
                if score > best:
                    best, stale = score, 0
                    torch.save(model.state_dict(), output / "best.pt")
                    best_epoch = epoch
                else:
                    stale += 1
                if stale >= config["patience"]:
                    break
        model.load_state_dict(torch.load(output / "best.pt", map_location=device, weights_only=True))
        model.eval()
        result = {"metadata": metadata, "status": "DEVELOPMENT_SCREEN_COMPLETE",
                  "best_epoch": best_epoch, "parameters": sum(param.numel() for param in model.parameters()),
                  "conditions": {}}
        for condition in ("natural", "expression_block", "pathway_absent"):
            with torch.no_grad():
                scores = model(intervene(batch, condition, config["evaluation_seed"])).sigmoid().cpu().numpy()[select_ids]
            result["conditions"][condition] = metrics(arrays["select_labels"], scores)
            np.savez(output / (condition + ".npz"), ids=select_ids, scores=scores, labels=arrays["select_labels"])
        result["files"] = {path.name: sha(path) for path in output.iterdir() if path.is_file()}
        temporary = output / "COMPLETE.tmp"
        temporary.write_text(json.dumps(result, indent=2))
        temporary.replace(output / "COMPLETE.json")
    except Exception as error:
        (output / "FAILED.json").write_text(json.dumps({"error": repr(error)}))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--admission")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--synthetic", action="store_true")
    arguments = parser.parse_args()
    if not arguments.synthetic and not arguments.admission:
        parser.error("Real data requires --admission")
    if arguments.synthetic and Path(arguments.data).resolve().parent != Path(__file__).resolve().parents[1] / "scratch/wb/synthetic":
        parser.error("--synthetic only accepts the isolated fixture directory")
    run(arguments)

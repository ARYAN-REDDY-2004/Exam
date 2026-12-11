"""
Evaluation: predictions, metrics (accuracy, precision, recall, F1 - per class and
macro / micro / weighted), confusion matrix and a readable performance report.

Run on its own to re-evaluate a saved checkpoint:
    python evaluate.py --run custom_cnn
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from torch.utils.data import DataLoader

import config
from data import PlanesDataset, eval_transform, load_rgb
from model import load_trained_model
from plots import plot_confusion_matrix, plot_misclassified
from utils import get_device, load_json, save_json


@torch.no_grad()
def collect_predictions(model, loader, device, criterion=None):
    """Run the model over a loader. Returns (probabilities N x C, true labels N, mean loss)."""
    model.eval()
    probs, labels, loss_sum, n = [], [], 0.0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(x)
        logits = logits.float()
        if criterion is not None:
            loss_sum += criterion(logits, y).item() * x.size(0)
        n += x.size(0)
        probs.append(logits.softmax(dim=1).cpu())
        labels.append(y.cpu())
    return torch.cat(probs).numpy(), torch.cat(labels).numpy(), (loss_sum / n if criterion else None)


def compute_metrics(y_true, y_pred, classes: list[str]) -> dict:
    """Accuracy plus per-class and averaged precision / recall / F1."""
    k = list(range(len(classes)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=k, average=None, zero_division=0)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "n_images": int(len(y_true)),
        "n_correct": int((np.asarray(y_true) == np.asarray(y_pred)).sum()),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]),
                          "f1": float(f[i]), "support": int(s[i])} for i, c in enumerate(classes)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=k).tolist(),
    }
    for avg in ("macro", "micro", "weighted"):
        ap, ar, af, _ = precision_recall_fscore_support(y_true, y_pred, labels=k,
                                                        average=avg, zero_division=0)
        out[avg] = {"precision": float(ap), "recall": float(ar), "f1": float(af)}
    return out


def format_report(m: dict, classes: list[str], title: str) -> str:
    """Plain-text table of the metrics, written to performance_report.txt."""
    lines = [title, "=" * len(title),
             f"Accuracy: {m['accuracy']:.2%}  ({m['n_correct']} of {m['n_images']} images correct)", "",
             f"{'Class':<16}{'Precision':>10}{'Recall':>10}{'F1-score':>10}{'Images':>8}"]
    for c in classes:
        pc = m["per_class"][c]
        lines.append(f"{c:<16}{pc['precision']:>10.3f}{pc['recall']:>10.3f}{pc['f1']:>10.3f}{pc['support']:>8}")
    lines.append("-" * 54)
    for avg in ("macro", "micro", "weighted"):
        a = m[avg]
        lines.append(f"{avg + ' average':<16}{a['precision']:>10.3f}{a['recall']:>10.3f}{a['f1']:>10.3f}{m['n_images']:>8}")
    lines += ["", "Confusion matrix (rows = true class, columns = predicted class)",
              " " * 16 + "".join(f"{c[:13]:>14}" for c in classes)]
    for c, row in zip(classes, m["confusion_matrix"]):
        lines.append(f"{c:<16}" + "".join(f"{v:>14}" for v in row))
    return "\n".join(lines)


def misclassified(paths, y_true, probs, classes):
    pred = probs.argmax(1)
    return [{"image": p, "true": classes[t], "predicted": classes[q], "confidence": float(probs[i, q])}
            for i, (p, t, q) in enumerate(zip(paths, y_true, pred)) if t != q]


def evaluate_split(model, loader, paths, classes, device, split_name: str, run_dir: Path,
                   pretty_run_name: str) -> tuple[dict, str]:
    """Evaluate one split, save its confusion-matrix figure, return (metrics, report text)."""
    probs, y, _ = collect_predictions(model, loader, device)
    m = compute_metrics(y, probs.argmax(1), classes)
    m["misclassified"] = misclassified(paths, y, probs, classes)
    plot_confusion_matrix(m["confusion_matrix"], classes,
                          run_dir / f"confusion_matrix_{split_name}.png",
                          f"{pretty_run_name}: {split_name} set ({m['n_images']} images)")
    plot_misclassified(m["misclassified"], config.ROOT, run_dir / f"misclassified_{split_name}_images.png")
    text = format_report(m, classes, f"{pretty_run_name} - {split_name.upper()} SET")
    if m["misclassified"]:
        text += "\n\nMisclassified images:\n" + "\n".join(
            f"  {e['image']}: actually {e['true']}, predicted {e['predicted']} "
            f"({e['confidence']:.0%} confident)" for e in m["misclassified"])
    return m, text


def main():
    ap = argparse.ArgumentParser(description="Re-evaluate a trained run on its validation and test sets.")
    ap.add_argument("--run", default="custom_cnn", help="folder name inside outputs/")
    args = ap.parse_args()
    run_dir = config.OUTPUT_DIR / args.run
    device = get_device()
    model, ckpt = load_trained_model(run_dir / "best_model.pt", device)
    split = load_json(run_dir / "data_split.json")
    tfm = eval_transform(ckpt["img_size"], ckpt["mean"], ckpt["std"], ckpt["resize_mode"])
    results, texts = {}, []
    for name in ("validation", "test"):
        paths = split[name]
        labels = [ckpt["classes"].index(Path(p).parent.name) for p in paths]
        ds = PlanesDataset([load_rgb(config.ROOT / p) for p in paths], labels, tfm)
        m, t = evaluate_split(model, DataLoader(ds, batch_size=64), paths, ckpt["classes"],
                              device, name, run_dir, ckpt["pretty_name"])
        results[name] = m
        texts.append(t)
        print(t + "\n")
    save_json(results, run_dir / "evaluation_results.json")
    (run_dir / "performance_report.txt").write_text("\n\n\n".join(texts), encoding="utf-8")


if __name__ == "__main__":
    main()

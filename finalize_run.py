"""
Produce the end-of-training outputs for a run that was stopped by hand, using only
what was saved while it trained (best_model.pt, training_history.csv, data_split.json).

    python finalize_run.py --run custom_cnn
    python finalize_run.py --run experiments/custom_cnn_center_crop

Writes training_curves.png, confusion matrices, performance_report.txt,
evaluation_results.json and run_summary.json - the same files train.py writes when it
finishes normally.
"""
import argparse
import csv
import platform

import torch
import torchvision
from torch.utils.data import DataLoader

import config
from data import PlanesDataset, eval_transform, load_rgb
from evaluate import evaluate_split
from model import count_parameters, describe_layers, load_trained_model
from plots import plot_training_curves
from utils import get_device, load_json, save_json


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="folder inside outputs/")
    args = ap.parse_args()
    run_dir = config.OUTPUT_DIR / args.run
    device = get_device()

    with open(run_dir / "training_history.csv") as fh:
        history = [{k: (int(v) if k == "epoch" else float(v)) for k, v in row.items()}
                   for row in csv.DictReader(fh)]
    model, ckpt = load_trained_model(run_dir / "best_model.pt", device)
    classes, best_epoch, pretty = ckpt["classes"], ckpt["epoch"], ckpt["pretty_name"]
    label = pretty + (" (centre crop)" if ckpt["resize_mode"] == "center_crop" else "")

    plot_training_curves(history, best_epoch, run_dir / "training_curves.png",
                         f"{label}: training vs validation")

    split = load_json(run_dir / "data_split.json")
    tfm = eval_transform(ckpt["img_size"], ckpt["mean"], ckpt["std"], ckpt["resize_mode"])
    results, texts = {}, []
    for name in ("validation", "test"):
        paths = split[name]
        labels = [classes.index(p.replace("\\", "/").split("/")[-2]) for p in paths]
        ds = PlanesDataset([load_rgb(config.ROOT / p, ckpt["preload_size"]) for p in paths], labels, tfm)
        m, text = evaluate_split(model, DataLoader(ds, batch_size=64), paths, classes, device,
                                 name, run_dir, label)
        results[name] = m
        texts.append(text)
        print(text + "\n")
    save_json(results, run_dir / "evaluation_results.json")
    (run_dir / "performance_report.txt").write_text("\n\n\n".join(texts), encoding="utf-8")

    hp = ckpt["hyperparameters"]
    counts = [sum(1 for p in split["train"] if p.replace("\\", "/").split("/")[-2] == c) for c in classes]
    n = sum(counts)
    save_json({
        "model": label, "arch": ckpt["arch"], "trainable_parameters": count_parameters(model),
        "hyperparameters": hp, "seed": ckpt["seed"], "resize_mode": ckpt["resize_mode"],
        "optimizer": "AdamW", "scheduler": "ReduceLROnPlateau(val loss, factor 0.5)",
        "loss": "CrossEntropyLoss with class weights",
        "class_weights": {c: round(n / (len(classes) * k), 4) for c, k in zip(classes, counts)},
        "classes": classes, "split_sizes": {k: len(v) for k, v in split.items()},
        "train_counts": counts,
        "epochs_run": len(history), "stopped_early": False,
        "stopped_manually_after_epoch": len(history),
        "best_epoch": best_epoch, "best_val_f1_macro": ckpt["val_f1_macro"],
        "best_val_acc": ckpt["val_acc"], "best_val_loss": ckpt["val_loss"],
        "training_minutes": round(sum(h["seconds"] for h in history) / 60, 2),
        "layers": describe_layers(model) if ckpt["arch"] == "cnn" else None,
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "torchvision": torchvision.__version__,
                        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None},
    }, run_dir / "run_summary.json")
    print(f"Outputs written to {run_dir.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()

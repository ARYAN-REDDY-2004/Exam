"""
Training loop (Q11) with best-checkpoint selection and early stopping (Q18).

    python train.py --arch cnn         # custom CNN from scratch  -> outputs/custom_cnn/
    python train.py --arch convnext    # pretrained ConvNeXt-Tiny -> outputs/convnext_transfer/

For every epoch it records training loss/accuracy and validation loss/accuracy/
precision/recall/macro-F1, saves the checkpoint whenever validation macro-F1 improves,
and stops early when it has not improved for ``patience`` epochs. The best checkpoint is
then evaluated on the validation and the held-out test set.
"""
import argparse
import csv
import platform
import time

import numpy as np
import torch
import torch.nn as nn
import torchvision

import config
from data import build_dataloaders
from evaluate import collect_predictions, compute_metrics, evaluate_split
from model import build_model, count_parameters, describe_layers, param_groups
from plots import plot_training_curves
from utils import get_device, get_logger, save_json, set_seed

RUN_NAMES = {"cnn": "custom_cnn", "convnext": "convnext_transfer"}
PRETTY = {"cnn": "Custom CNN", "convnext": "ConvNeXt-Tiny (transfer learning)"}
HISTORY_FIELDS = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc",
                  "val_precision_macro", "val_recall_macro", "val_f1_macro", "lr", "seconds"]


def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    """One pass over the training set. Returns (mean loss, accuracy) on the augmented batches."""
    model.train()
    loss_sum, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(x)
            loss = criterion(logits.float(), y)
        scaler.scale(loss).backward()            # back-propagation
        scaler.step(optimizer)                   # weight update
        scaler.update()
        loss_sum += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        n += x.size(0)
    return loss_sum / n, correct / n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", choices=["cnn", "convnext"], default="cnn")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--weight-decay", type=float)
    ap.add_argument("--patience", type=int, help="early-stopping patience (epochs)")
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--resize-mode", choices=["letterbox", "center_crop"], default=config.RESIZE_MODE)
    ap.add_argument("--run-name", help="output folder inside outputs/ (default: custom_cnn / convnext_transfer)")
    args = ap.parse_args()

    # ------------------------------------------------------------ configuration
    hp = dict(config.TRAIN_DEFAULTS[args.arch])
    for k in hp:
        v = getattr(args, k)
        if v is not None:
            hp[k] = v
    run_name, pretty = args.run_name or RUN_NAMES[args.arch], PRETTY[args.arch]
    run_dir = config.OUTPUT_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger(run_name, run_dir / "training_log.txt")

    set_seed(args.seed)
    device = get_device()
    log.info(f"Training {pretty}")
    log.info(f"Device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")
    log.info("Settings: " + ", ".join(f"{k}={v}" for k, v in hp.items())
             + f", seed={args.seed}, resize={args.resize_mode}")

    # ------------------------------------------------------------ data
    data = build_dataloaders(hp["batch_size"], args.seed, resize_mode=args.resize_mode)
    classes = data.classes
    save_json(data.split_paths, run_dir / "data_split.json")
    sizes = {k: len(v) for k, v in data.split_paths.items()}
    log.info(f"Classes: {', '.join(classes)}")
    log.info(f"Removed {data.n_duplicates} duplicate files. Split: {sizes['train']} train, "
             f"{sizes['validation']} validation, {sizes['test']} test (stratified)")
    log.info("Training images per class: " +
             ", ".join(f"{c} {n}" for c, n in zip(classes, data.train_counts)))

    # ------------------------------------------------------------ model, loss, optimiser
    model = build_model(args.arch, len(classes)).to(device)
    n_params = count_parameters(model)
    log.info(f"Model has {n_params:,} trainable parameters")

    # class weights = N / (C * n_c): rarer classes count more in the loss
    counts = np.array(data.train_counts, dtype=np.float64)
    class_weights = torch.tensor(counts.sum() / (len(classes) * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    log.info("Class weights in the loss: " +
             ", ".join(f"{c} {w:.2f}" for c, w in zip(classes, class_weights.tolist())))

    optimizer = torch.optim.AdamW(param_groups(model, args.arch, hp["lr"]), lr=hp["lr"],
                                  weight_decay=hp["weight_decay"])
    # halve the learning rate when validation loss stops improving
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(3, hp["patience"] // 4))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    # ------------------------------------------------------------ training loop
    history, best = [], {"f1": -1.0, "loss": float("inf"), "epoch": 0}
    epochs_without_improvement, stopped_early = 0, False
    ckpt_path = run_dir / "best_model.pt"
    t_start = time.time()
    log.info("-" * 96)
    for epoch in range(1, hp["epochs"] + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, data.train_loader, criterion, optimizer, scaler, device)

        probs, y_val, val_loss = collect_predictions(model, data.val_loader, device, criterion)
        vm = compute_metrics(y_val, probs.argmax(1), classes)
        scheduler.step(val_loss)

        row = {"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
               "val_loss": val_loss, "val_acc": vm["accuracy"],
               "val_precision_macro": vm["macro"]["precision"],
               "val_recall_macro": vm["macro"]["recall"], "val_f1_macro": vm["macro"]["f1"],
               "lr": optimizer.param_groups[0]["lr"], "seconds": time.time() - t0}
        history.append(row)

        # Best model = highest validation macro-F1; ties broken by lower validation loss.
        f1 = vm["macro"]["f1"]
        improved = f1 > best["f1"] + 1e-6 or (abs(f1 - best["f1"]) <= 1e-6 and val_loss < best["loss"])
        # everything needed to rebuild the model and reproduce its preprocessing
        checkpoint = {
            "state_dict": model.state_dict(), "arch": args.arch, "pretty_name": pretty,
            "classes": classes, "img_size": config.IMG_SIZE, "preload_size": config.PRELOAD_SIZE,
            "mean": config.MEAN, "std": config.STD, "resize_mode": args.resize_mode, "epoch": epoch,
            "val_f1_macro": f1, "val_acc": vm["accuracy"], "val_loss": val_loss,
            "hyperparameters": hp, "seed": args.seed,
            "torch_version": torch.__version__, "torchvision_version": torchvision.__version__,
        }
        if improved:
            best = {"f1": f1, "loss": val_loss, "epoch": epoch, "acc": vm["accuracy"]}
            epochs_without_improvement = 0
            torch.save(checkpoint, ckpt_path)                        # best_model.pt
        else:
            epochs_without_improvement += 1
        # last_model.pt: overwritten every epoch; also holds optimiser/scheduler state for resuming
        torch.save({**checkpoint, "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict()},
                   run_dir / "last_model.pt")

        log.info(f"Epoch {epoch:3d}/{hp['epochs']} | train loss {tr_loss:.4f} acc {tr_acc:6.1%} | "
                 f"val loss {val_loss:.4f} acc {vm['accuracy']:6.1%} macro-F1 {f1:.3f} | "
                 f"lr {row['lr']:.1e} | {row['seconds']:.1f}s" + ("  <- best so far, saved" if improved else ""))

        with open(run_dir / "training_history.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=HISTORY_FIELDS)
            w.writeheader()
            w.writerows({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()} for r in history)

        if epochs_without_improvement >= hp["patience"]:
            stopped_early = True
            log.info(f"Early stopping: validation macro-F1 has not improved for {hp['patience']} epochs.")
            break
    train_minutes = (time.time() - t_start) / 60
    log.info("-" * 96)
    log.info(f"Finished after {len(history)} epochs in {train_minutes:.1f} min. "
             f"Best epoch {best['epoch']}: val macro-F1 {best['f1']:.3f}, val accuracy {best['acc']:.1%}")

    plot_training_curves(history, best["epoch"], run_dir / "training_curves.png",
                         f"{pretty}: training vs validation")

    # ------------------------------------------------------------ final evaluation with the best checkpoint
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    results, texts = {}, []
    for name, loader in (("validation", data.val_loader), ("test", data.test_loader)):
        m, text = evaluate_split(model, loader, data.split_paths[name], classes, device, name, run_dir, pretty)
        results[name] = m
        texts.append(text)
        log.info("\n" + text + "\n")
    save_json(results, run_dir / "evaluation_results.json")
    (run_dir / "performance_report.txt").write_text("\n\n\n".join(texts), encoding="utf-8")

    save_json({
        "model": pretty, "arch": args.arch, "trainable_parameters": n_params,
        "hyperparameters": hp, "seed": args.seed, "resize_mode": args.resize_mode, "optimizer": "AdamW",
        "scheduler": "ReduceLROnPlateau(val loss, factor 0.5)",
        "loss": "CrossEntropyLoss with class weights",
        "class_weights": dict(zip(classes, [round(w, 4) for w in class_weights.tolist()])),
        "classes": classes, "split_sizes": sizes, "train_counts": data.train_counts,
        "duplicates_removed": data.n_duplicates,
        "epochs_run": len(history), "stopped_early": stopped_early,
        "best_epoch": best["epoch"], "best_val_f1_macro": best["f1"], "best_val_acc": best["acc"],
        "best_val_loss": best["loss"], "training_minutes": round(train_minutes, 2),
        "layers": describe_layers(model) if args.arch == "cnn" else None,
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "torchvision": torchvision.__version__,
                        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None},
    }, run_dir / "run_summary.json")
    log.info(f"All results saved in {run_dir.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()

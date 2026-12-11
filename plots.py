"""
All figures used in the report (matplotlib, saved as PNG).

Styling: thin 2 px lines, recessive light-grey grid, text in neutral greys, and a
fixed colour per series (training = blue, validation = orange) so the same quantity
always has the same colour in every figure.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#bdbdbd"
BLUE = "#257de0"      # series 1: training / all files
ORANGE = "#f47230"    # series 2: validation / unique files
SEQ_BLUE = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "text.color": TEXT, "axes.labelcolor": TEXT_2, "axes.edgecolor": AXIS,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": TEXT,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def _grid(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_training_curves(history: list[dict], best_epoch: int, out_path: Path, title: str):
    """Two panels: loss and accuracy per epoch, training vs validation, best epoch marked."""
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    panels = [("Loss", "train_loss", "val_loss", "{:.3f}"),
              ("Accuracy", "train_acc", "val_acc", "{:.1%}")]
    for ax, (name, tk, vk, fmt) in zip(axes, panels):
        tr = [h[tk] for h in history]
        va = [h[vk] for h in history]
        ax.plot(ep, tr, color=BLUE, lw=2, label=f"Training {name.lower()}")
        ax.plot(ep, va, color=ORANGE, lw=2, label=f"Validation {name.lower()}")
        ax.axvline(best_epoch, color=TEXT_2, lw=1, ls="--")
        bv = history[best_epoch - 1][vk]
        ax.scatter([best_epoch], [bv], s=60, color=ORANGE, edgecolor="white", lw=2, zorder=5)
        ax.annotate(f"best epoch {best_epoch}\nval {name.lower()} {fmt.format(bv)}",
                    (best_epoch, bv), xytext=(-12, -42 if name == "Loss" else 26),
                    textcoords="offset points", fontsize=8.5, color=TEXT, ha="right",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRID),
                    arrowprops=dict(arrowstyle="-", color=TEXT_2, lw=0.8))
        ax.set_xlabel("Epoch")
        ax.set_ylabel(name)
        ax.set_title(name)
        if name == "Accuracy":
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        _grid(ax)
        ax.legend(frameon=False, fontsize=9, loc="upper right" if name == "Loss" else "lower right")
    fig.suptitle(title, fontsize=12, fontweight="bold", color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_confusion_matrix(cm, classes: list[str], out_path: Path, title: str):
    """Counts with row-percentages. Rows = true class, columns = predicted class."""
    cm = np.asarray(cm)
    row_pct = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    ax.imshow(row_pct, cmap=cmap, vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            dark = row_pct[i, j] > 0.55
            ax.text(j, i, f"{cm[i, j]}\n{row_pct[i, j]:.0%}", ha="center", va="center",
                    fontsize=11, color="white" if dark else TEXT,
                    fontweight="bold" if i == j else "normal")
    labels = [c.replace("_", " ").title() for c in classes]
    ax.set_xticks(range(len(classes)), labels)
    ax.set_yticks(range(len(classes)), labels, rotation=90, va="center")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, len(classes)), minor=True)
    ax.set_yticks(np.arange(-.5, len(classes)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_class_distribution(classes, all_counts, unique_counts, out_path: Path):
    """Grouped bars: files on disk vs unique images per class."""
    labels = [c.replace("_", " ").title() for c in classes]
    x = np.arange(len(classes))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7, 3.8))
    b1 = ax.bar(x - w / 2 - 0.01, all_counts, w, color=BLUE, label="All files on disk")
    b2 = ax.bar(x + w / 2 + 0.01, unique_counts, w, color=ORANGE, label="Unique images (duplicates removed)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 6, str(int(b.get_height())),
                    ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Number of images")
    ax.set_title("Images per class", loc="left")
    ax.set_ylim(0, max(all_counts) * 1.15)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_misclassified(errors: list[dict], root: Path, out_path: Path, cols: int = 6, tile: int = 160):
    """Contact sheet of wrongly classified images, captioned 'true -> predicted (confidence)'."""
    if not errors:
        return
    short = {"FIGHTER": "Fighter", "ROTARY_WINGS": "Rotary", "TRANSPORT": "Transport"}
    rows = int(np.ceil(len(errors) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.9, rows * 2.15))
    for ax, i in zip(np.ravel(axes), range(rows * cols)):
        ax.axis("off")
        if i >= len(errors):
            continue
        e = errors[i]
        img = Image.open(root / e["image"]).convert("RGB")
        img.thumbnail((tile * 2, tile))
        ax.imshow(img)
        ax.set_title(f"{short.get(e['true'], e['true'])} → {short.get(e['predicted'], e['predicted'])}"
                     f" ({e['confidence']:.0%})\n{Path(e['image']).name}", fontsize=7.5, color=TEXT)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_sample_grid(paths_by_class: dict, out_path: Path, per_class: int = 5, tile: int = 160):
    """A few example images from every class, centre-cropped to squares."""
    classes = list(paths_by_class)
    fig, axes = plt.subplots(len(classes), per_class, figsize=(per_class * 1.9, len(classes) * 2.0))
    for r, cls in enumerate(classes):
        for c in range(per_class):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(paths_by_class[cls]):
                img = Image.open(paths_by_class[cls][c]).convert("RGB")
                s = min(img.size)
                l, t = (img.width - s) // 2, (img.height - s) // 2
                ax.imshow(img.crop((l, t, l + s, t + s)).resize((tile, tile)))
            if c == 0:
                ax.set_title(cls.replace("_", " ").title(), loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

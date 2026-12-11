"""
Data handling: scanning the folder, removing duplicates, stratified splitting,
preprocessing / augmentation transforms and the PyTorch Dataset.
"""
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import config


# ============================================================== scanning
@dataclass
class ImageRecord:
    path: Path
    label: int
    md5: str
    fmt: str          # real file format reported by PIL (JPEG, PNG, ...)
    mode: str         # colour mode (RGB, L, RGBA, P, CMYK)
    width: int
    height: int
    duplicate_of: Path | None = None   # set if this file is a byte-identical copy


def list_classes(data_dir: Path = config.DATA_DIR) -> list[str]:
    """Class names = visible sub-folders that contain at least one image (skips .git etc.)."""
    return sorted(
        d.name for d in data_dir.iterdir()
        if d.is_dir() and not d.name.startswith(".")
        and any(f.suffix.lower() in config.IMG_EXTS for f in d.iterdir())
    )


def scan_dataset(data_dir: Path = config.DATA_DIR) -> tuple[list[str], list[ImageRecord], list[Path]]:
    """Read every image once: hash it, record format/size, and flag exact duplicates.

    Returns (classes, records, unreadable_paths). Duplicates are kept in ``records``
    with ``duplicate_of`` set so they can be reported, but they are excluded from training.
    """
    classes = list_classes(data_dir)
    records, unreadable, first_seen = [], [], {}
    for label, cls in enumerate(classes):
        for p in sorted((data_dir / cls).iterdir()):
            if p.suffix.lower() not in config.IMG_EXTS:
                continue
            raw = p.read_bytes()
            md5 = hashlib.md5(raw).hexdigest()
            try:
                with Image.open(p) as im:
                    fmt, mode, (w, h) = im.format, im.mode, im.size
                    im.verify()
            except Exception:
                unreadable.append(p)
                continue
            rec = ImageRecord(p, label, md5, fmt, mode, w, h)
            if md5 in first_seen:
                rec.duplicate_of = first_seen[md5].path
            else:
                first_seen[md5] = rec
            records.append(rec)
    return classes, records, unreadable


def unique_samples(records: list[ImageRecord]) -> list[ImageRecord]:
    """Keep one copy of each image. Copies would otherwise leak between train and test."""
    return [r for r in records if r.duplicate_of is None]


# ============================================================== splitting
def stratified_split(labels: list[int], seed: int = config.SEED,
                     val_frac: float = config.VAL_FRACTION,
                     test_frac: float = config.TEST_FRACTION):
    """Return index arrays (train, val, test). Every subset keeps the class proportions."""
    idx = np.arange(len(labels))
    tr, rest = train_test_split(idx, test_size=val_frac + test_frac,
                                stratify=labels, random_state=seed)
    rest_labels = [labels[i] for i in rest]
    va, te = train_test_split(rest, test_size=test_frac / (val_frac + test_frac),
                              stratify=rest_labels, random_state=seed)
    return np.sort(tr), np.sort(va), np.sort(te)


# ============================================================== preprocessing
def load_rgb(path: Path, size: int = config.PRELOAD_SIZE) -> Image.Image:
    """Open an image and bring it to a common form:
    EXIF rotation applied, transparency flattened onto white, 3-channel RGB,
    shorter side resized to ``size`` (aspect ratio preserved)."""
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        img = bg
    else:
        img = img.convert("RGB")      # also handles greyscale (L) and CMYK
    w, h = img.size
    s = size / min(w, h)
    return img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)


def _fill(mean):
    """Padding colour = dataset mean colour, which becomes ~0 after normalisation."""
    return tuple(int(round(m * 255)) for m in mean)


class Letterbox:
    """Resize so the *longer* side equals ``size`` and pad the rest to a square.
    Keeps the whole aircraft (no cropping) and its true proportions (no stretching)."""

    def __init__(self, size: int, fill=(124, 116, 104)):
        self.size, self.fill = size, fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        s = self.size / max(w, h)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        canvas = Image.new("RGB", (self.size, self.size), self.fill)
        canvas.paste(img.resize((nw, nh), Image.BICUBIC), ((self.size - nw) // 2, (self.size - nh) // 2))
        return canvas


def _resize_step(resize_mode: str, img_size: int, mean):
    """Bring any image to img_size x img_size.
    'letterbox'  : fit whole image, pad to square (default)
    'center_crop': resize shorter side, cut the centre square (loses the edges of wide images)"""
    if resize_mode == "letterbox":
        return [Letterbox(img_size, _fill(mean))]
    if resize_mode == "center_crop":
        return [transforms.Resize(img_size), transforms.CenterCrop(img_size)]
    raise ValueError(f"unknown resize mode '{resize_mode}'")


def eval_transform(img_size: int = config.IMG_SIZE, mean=config.MEAN, std=config.STD,
                   resize_mode: str = config.RESIZE_MODE):
    """Deterministic preprocessing used for validation, test and inference."""
    return transforms.Compose(_resize_step(resize_mode, img_size, mean) + [
        transforms.ToTensor(),                 # HWC uint8 [0,255] -> CHW float [0,1]
        transforms.Normalize(mean, std),       # per-channel standardisation
    ])


def train_transform(img_size: int = config.IMG_SIZE, mean=config.MEAN, std=config.STD,
                    resize_mode: str = config.RESIZE_MODE):
    """Training preprocessing = the eval pipeline + random augmentation.
    Augmentation is applied on the fly, so every epoch sees a new variant of each image."""
    fill = _fill(mean)
    return transforms.Compose(_resize_step(resize_mode, img_size, mean) + [
        # ---- augmentation ----
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15, fill=fill),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=10, fill=fill),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        # ---- tensor + normalisation ----
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


# ============================================================== dataset
class PlanesDataset(Dataset):
    """In-memory dataset: images are decoded and resized once, transforms run per access."""

    def __init__(self, images: list[Image.Image], labels: list[int], transform):
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(self.images[i]), self.labels[i]


@dataclass
class DataBundle:
    classes: list[str]
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    split_paths: dict           # {"train": [...], "validation": [...], "test": [...]} relative paths
    train_counts: list[int]     # images per class in the training split
    n_duplicates: int


def build_dataloaders(batch_size: int, seed: int = config.SEED, img_size: int = config.IMG_SIZE,
                      resize_mode: str = config.RESIZE_MODE) -> DataBundle:
    classes, records, _ = scan_dataset()
    uniq = unique_samples(records)
    labels = [r.label for r in uniq]
    tr, va, te = stratified_split(labels, seed)

    images = [load_rgb(r.path) for r in uniq]

    def subset(ix, tfm):
        return PlanesDataset([images[i] for i in ix], [labels[i] for i in ix], tfm)

    g = torch.Generator().manual_seed(seed)      # reproducible shuffling order
    train_tfm = train_transform(img_size, resize_mode=resize_mode)
    eval_tfm = eval_transform(img_size, resize_mode=resize_mode)
    train_loader = DataLoader(subset(tr, train_tfm), batch_size=batch_size,
                              shuffle=True, drop_last=True, generator=g, pin_memory=True)
    val_loader = DataLoader(subset(va, eval_tfm), batch_size=64, pin_memory=True)
    test_loader = DataLoader(subset(te, eval_tfm), batch_size=64, pin_memory=True)

    rel = lambda ix: [str(uniq[i].path.relative_to(config.ROOT)) for i in ix]
    return DataBundle(
        classes=classes,
        train_loader=train_loader, val_loader=val_loader, test_loader=test_loader,
        split_paths={"train": rel(tr), "validation": rel(va), "test": rel(te)},
        train_counts=np.bincount([labels[i] for i in tr], minlength=len(classes)).tolist(),
        n_duplicates=len(records) - len(uniq),
    )

r"""
Inference script (Q22): predict the class of one or more aircraft images.

    python predict.py path\to\image.jpg
    python predict.py path\to\folder --model outputs\convnext_transfer\best_model.pt

From Python:
    from predict import predict_image
    label, confidence = predict_image("Planes/FIGHTER/img (1).jpg")
"""
import argparse
from functools import lru_cache
from pathlib import Path

import torch

import config
from data import eval_transform, load_rgb
from model import load_trained_model
from utils import get_device

DEFAULT_MODEL = config.OUTPUT_DIR / "custom_cnn" / "best_model.pt"


@lru_cache(maxsize=4)
def _load(model_path: str):
    """Load model + matching preprocessing once and reuse it for later calls."""
    device = get_device()
    model, ckpt = load_trained_model(model_path, device)
    tfm = eval_transform(ckpt["img_size"], ckpt["mean"], ckpt["std"], ckpt["resize_mode"])
    return model, ckpt, tfm, device


@torch.no_grad()
def predict_image(image_path, model_path=DEFAULT_MODEL, return_all=False):
    """Predict the aircraft class of one image.

    Applies exactly the validation preprocessing stored in the checkpoint
    (RGB conversion, letterbox/centre-crop resize, normalisation), then softmax over the logits.
    Returns (class name, confidence in [0, 1]); with ``return_all=True`` also a dict of
    every class probability.
    """
    model, ckpt, tfm, device = _load(str(model_path))
    x = tfm(load_rgb(Path(image_path), ckpt["preload_size"])).unsqueeze(0).to(device)
    probs = model(x).float().softmax(dim=1)[0].cpu()
    k = int(probs.argmax())
    label, conf = ckpt["classes"][k], float(probs[k])
    if return_all:
        return label, conf, {c: float(p) for c, p in zip(ckpt["classes"], probs)}
    return label, conf


def main():
    ap = argparse.ArgumentParser(description="Predict the class of aircraft images.")
    ap.add_argument("inputs", nargs="+", help="image files and/or folders")
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help="checkpoint to use")
    args = ap.parse_args()

    files = []
    for item in args.inputs:
        p = Path(item)
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.suffix.lower() in config.IMG_EXTS)
        elif p.is_file():
            files.append(p)
        else:
            print(f"Skipping '{item}': file not found")
    for f in files:
        try:
            label, conf, allp = predict_image(f, args.model, return_all=True)
        except Exception as e:  # unreadable / corrupt image
            print(f"{f}: could not read this image ({e})")
            continue
        others = ", ".join(f"{c} {p:.1%}" for c, p in allp.items())
        print(f"{f}  ->  {label}  ({conf:.1%} confident)   [{others}]")


if __name__ == "__main__":
    main()

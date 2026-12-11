"""
Central configuration for the aircraft classifier.

Every script imports its paths and default hyper-parameters from here, so a single
edit changes the whole pipeline and the values are recorded in each checkpoint.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Planes"          # one sub-folder per class
OUTPUT_DIR = ROOT / "outputs"       # everything the pipeline produces
DATASET_OUT = OUTPUT_DIR / "dataset"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ---------------------------------------------------------------- reproducibility
SEED = 42

# ---------------------------------------------------------------- data split
# 70 % train / 15 % validation / 15 % test, stratified by class
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

# ---------------------------------------------------------------- preprocessing
IMG_SIZE = 224           # network input: 224 x 224 RGB
PRELOAD_SIZE = 256       # images are resized once (shorter side) and cached in RAM
# How a non-square image becomes 224 x 224:
#   "letterbox"   - shrink the whole image to fit and pad the borders (keeps the full aircraft)
#   "center_crop" - resize the shorter side and cut out the centre square
# Most images are wide (median width/height = 1.78), so centre-cropping throws away a lot.
RESIZE_MODE = "letterbox"
# ImageNet channel statistics. Used for both models so preprocessing is identical;
# the pretrained ConvNeXt *requires* these values.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# ---------------------------------------------------------------- training defaults per architecture
TRAIN_DEFAULTS = {
    # custom CNN trained from scratch (Q4)
    "cnn": dict(epochs=50, batch_size=32, lr=1e-3, weight_decay=5e-4, patience=20),
    # ImageNet-pretrained ConvNeXt-Tiny, fine-tuned (comparison / transfer learning)
    "convnext": dict(epochs=25, batch_size=32, lr=1e-4, weight_decay=0.05, patience=8),
}

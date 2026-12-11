"""
Run the whole aircraft-classification pipeline in one go.

    python t1.py                  # inspect data -> train custom CNN -> train ConvNeXt -> build report
    python t1.py --skip-convnext  # only the custom CNN

Each step can also be run on its own:
    python inspect_dataset.py                 (Q1  dataset statistics)
    python train.py --arch cnn                (Q4/Q11 custom CNN, logs, curves, metrics)
    python train.py --arch convnext           (transfer-learning comparison)
    python evaluate.py --run custom_cnn       (Q12/Q13 re-evaluate a saved checkpoint)
    python predict.py path\\to\\image.jpg       (Q22 inference)
    python build_report.py                    (Word technical report)
"""
import argparse
import subprocess
import sys

STEPS = [
    ("Inspecting the dataset", ["inspect_dataset.py"]),
    ("Training the custom CNN", ["train.py", "--arch", "cnn"]),
    ("Training the ConvNeXt transfer-learning model", ["train.py", "--arch", "convnext"]),
    ("Building the Word report", ["build_report.py"]),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-convnext", action="store_true")
    ap.add_argument("--skip-report", action="store_true")
    args = ap.parse_args()
    for title, cmd in STEPS:
        if args.skip_convnext and "convnext" in cmd:
            continue
        if args.skip_report and cmd[0] == "build_report.py":
            continue
        print(f"\n=== {title} ===")
        subprocess.run([sys.executable, *cmd], check=True)
    print("\nDone. Results are in the outputs/ folder.")


if __name__ == "__main__":
    main()

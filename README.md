# Aircraft image classifier (Fighter / Rotary Wings / Transport)

## How to run

Open a terminal in this folder (PowerShell), then:

```powershell
# one-time setup (already done on this machine; the venv is ready)
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt

# predict an image (uses outputs\custom_cnn\best_model.pt)
.\venv\Scripts\python.exe predict.py "Planes\FIGHTER\img (1).jpg"
.\venv\Scripts\python.exe predict.py "C:\some\folder"          # every image in a folder

# run the whole pipeline: inspect data -> train -> evaluate -> build Word report
.\venv\Scripts\python.exe t1.py --skip-convnext
```

Single steps:

| Command | What it does |
|---|---|
| `python inspect_dataset.py` | Dataset statistics (Q1) → `outputs\dataset\` |
| `python train.py --arch cnn` | Train the custom CNN, max 50 epochs, ~2–3 min on GPU → `outputs\custom_cnn\` |
| `python train.py --arch cnn --resize-mode center_crop --run-name experiments\custom_cnn_center_crop` | The centre-crop comparison run |
| `python train.py --arch convnext` | Optional pretrained ConvNeXt comparison → `outputs\convnext_transfer\` |
| `python evaluate.py --run custom_cnn` | Re-evaluate a saved model on validation + test |
| `python predict.py <image or folder>` | Inference (Q22) |
| `python build_report.py` | Rebuild the Word report |

(Use `.\venv\Scripts\python.exe` in place of `python` if the venv isn't activated.)

## Deliverables

| Required | File |
|---|---|
| Source code | `config.py`, `data.py`, `model.py`, `train.py`, `evaluate.py`, `plots.py`, `utils.py`, `inspect_dataset.py`, `finalize_run.py`, `t1.py` |
| Trained model | `outputs\custom_cnn\best_model.pt` |
| Training logs | `outputs\custom_cnn\training_log.txt`, `outputs\custom_cnn\training_history.csv` |
| Performance report | `outputs\custom_cnn\performance_report.txt`, `evaluation_results.json`, `confusion_matrix_validation.png`, `confusion_matrix_test.png` |
| Curves | `outputs\custom_cnn\training_curves.png` |
| Technical report | `Technical_Report.docx` |
| Inference script | `predict.py` |
| Extra notes | `DECISIONS.md`, `ERROR_ANALYSIS.md`, `LIMITATIONS.md` |

## Reproducibility

Seed 42, deterministic GPU settings, saved split (`data_split.json`) and pinned versions.
Checked: retraining with `python train.py --arch cnn --run-name experiments\reproducibility_check`
gave **identical** numbers for all 50 epochs (same best epoch 46, same scores).

## Results (custom CNN, best epoch 46)

| Set | Accuracy | Macro-F1 |
|---|---|---|
| Validation (84 images) | 77.4% | 0.767 |
| Test (85 images) | 75.3% | 0.722 |

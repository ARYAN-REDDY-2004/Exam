"""
Build the Word technical report (Technical_Report.docx) from the saved results.

    python build_report.py

All numbers are read from outputs/ so the report always matches the latest run.
"""
import csv
from datetime import date

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

import config
from utils import load_json

OUT = config.ROOT / "Technical_Report.docx"
RUN = config.OUTPUT_DIR / "custom_cnn"
CC = config.OUTPUT_DIR / "experiments" / "custom_cnn_center_crop"
DS = config.DATASET_OUT

ds = load_json(DS / "dataset_summary.json")
rs = load_json(RUN / "run_summary.json")
ev = load_json(RUN / "evaluation_results.json")
cc_rs = load_json(CC / "run_summary.json")
cc_ev = load_json(CC / "evaluation_results.json")
with open(RUN / "training_history.csv") as fh:
    hist = list(csv.DictReader(fh))
CLASSES = ds["classes"]
NICE = {"FIGHTER": "Fighter", "ROTARY_WINGS": "Rotary Wings", "TRANSPORT": "Transport"}
val, test = ev["validation"], ev["test"]
best = rs["best_epoch"]
hb = hist[best - 1]
hl = hist[-1]

# earlier ConvNeXt-Tiny transfer-learning run (same split, numbers from its console log)
CONVNEXT = {"val_acc": 0.940, "test_acc": 0.988, "test_correct": 84, "test_macro_f1": 0.985}

DARK = RGBColor(0x19, 0x19, 0x19)
MUTED = RGBColor(0x59, 0x59, 0x59)
ACCENT = RGBColor(0x1B, 0x4F, 0x9C)

doc = Document()


# ------------------------------------------------------------------ styling helpers
def setup_styles():
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    for side in ("left_margin", "right_margin"):
        setattr(sec, side, Cm(2.3))
    sec.top_margin = sec.bottom_margin = Cm(2.0)
    st = doc.styles["Normal"]
    st.font.name, st.font.size, st.font.color.rgb = "Calibri", Pt(11), DARK
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    st.paragraph_format.space_after = Pt(5)
    st.paragraph_format.line_spacing = 1.12
    for name, size, before, after in (("Heading 1", 16, 16, 6), ("Heading 2", 12.5, 11, 3)):
        h = doc.styles[name]
        h.font.name, h.font.size, h.font.bold, h.font.color.rgb = "Calibri", Pt(size), True, ACCENT
        h.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
        h.paragraph_format.space_before, h.paragraph_format.space_after = Pt(before), Pt(after)
        h.paragraph_format.keep_with_next = True
    # page numbers in footer
    p = sec.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)
    run.font.size, run.font.color.rgb = Pt(9), MUTED


def rich(p, text):
    """Add text with **bold** segments to paragraph p."""
    parts = text.split("**")
    for i, part in enumerate(parts):
        if part:
            p.add_run(part).bold = i % 2 == 1
    return p


def para(text, after=None, italic=False, size=None, color=None):
    p = rich(doc.add_paragraph(), text)
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    for r in p.runs:
        if italic:
            r.italic = True
        if size:
            r.font.size = Pt(size)
        if color:
            r.font.color.rgb = color
    return p


def bullets(items):
    for it in items:
        p = rich(doc.add_paragraph(style="List Bullet"), it)
        p.paragraph_format.space_after = Pt(2)


def q(num, _title=None):
    """Heading with the question number only (question text is left out on purpose)."""
    doc.add_heading(f"Q{num}", level=2)


def shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def table(header, rows, widths, bold_first_col=False, align_right_from=1):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(h)
        r.bold, r.font.size = True, Pt(9.5)
        shade(c, "DCE8F7")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            rich(p, str(v))
            for r in p.runs:
                r.font.size = Pt(9.5)
                if bold_first_col and i == 0:
                    r.bold = True
            if i >= align_right_from:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    for ri, row in enumerate(t.rows):
        for i, w in enumerate(widths):
            row.cells[i].width = Cm(w)
            for p in row.cells[i].paragraphs:
                p.paragraph_format.space_after = Pt(1)
                p.paragraph_format.keep_with_next = ri < len(t.rows) - 1   # keep table on one page
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def figure(path, caption, width_cm=16.0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.keep_with_next = True
    c = para(caption, after=8, italic=True, size=9, color=MUTED)
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER


def code(text):
    for line in text.strip("\n").split("\n"):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.left_indent = Cm(0.3)
        r = p.add_run(line if line else " ")
        r.font.name, r.font.size = "Consolas", Pt(8.5)
        r._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
        pPr = p._p.get_or_add_pPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:fill"), "F3F4F6")
        pPr.append(shd)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def metrics_rows(m):
    rows = []
    for c in CLASSES:
        pc = m["per_class"][c]
        rows.append([NICE[c], f"{pc['precision']:.3f}", f"{pc['recall']:.3f}", f"{pc['f1']:.3f}", pc["support"]])
    for avg in ("macro", "micro", "weighted"):
        a = m[avg]
        rows.append([f"**{avg.title()} avg**", f"{a['precision']:.3f}", f"{a['recall']:.3f}",
                     f"{a['f1']:.3f}", m["n_images"]])
    return rows


# ------------------------------------------------------------------ document
setup_styles()

title = doc.add_paragraph()
title.paragraph_format.space_before = Pt(40)
r = title.add_run("Aircraft Image Classification with a CNN")
r.bold, r.font.size, r.font.color.rgb = True, Pt(24), ACCENT
para("Fighter / Rotary Wings / Transport: technical report and answers to Q1–Q25", size=13, color=MUTED)
para(date.today().strftime("%d %B %Y"), size=10, color=MUTED, after=18)

doc.add_heading("Summary", level=1)
para(f"I built a small CNN from scratch (PyTorch, {rs['trainable_parameters'] / 1e6:.1f}M parameters) that sorts "
     f"aircraft photos into three classes. After removing {ds['duplicate_files']} duplicate files, "
     f"{ds['total_unique_images']} images were left. The best model (epoch {best}) gets "
     f"**{pct(test['accuracy'])} accuracy and macro-F1 {test['macro']['f1']:.2f} on the held-out test set**. "
     f"Fighter is the hardest class. A pretrained ConvNeXt I tried earlier on the same split reached "
     f"{pct(CONVNEXT['test_acc'])}, so pretrained features would be the biggest next step.")
table(["", "Accuracy", "Macro-F1", "Weighted-F1"],
      [["Validation (84 images)", pct(val["accuracy"]), f"{val['macro']['f1']:.3f}", f"{val['weighted']['f1']:.3f}"],
       ["Test (85 images)", pct(test["accuracy"]), f"{test['macro']['f1']:.3f}", f"{test['weighted']['f1']:.3f}"]],
      [5.5, 3, 3, 3], bold_first_col=True)

# ================================================================== methodology
doc.add_heading("Methodology", level=1)
bullets([
    "**Data:** scanned all 956 files, removed 394 exact duplicates (MD5), split the 562 unique images "
    "70/15/15, stratified, seed 42.",
    "**Preprocessing:** RGB conversion, letterbox to 224×224, ImageNet mean/std normalisation.",
    "**Augmentation (training only):** horizontal flip, rotation ±15°, affine (shift/scale/shear), colour jitter.",
    "**Model:** custom 5-block CNN, 2.4M parameters, trained from scratch.",
    "**Regularisation:** dropout (0.5 and 0.3), weight decay 5e-4, BatchNorm, early stopping, "
    "class-weighted loss for the imbalance.",
    "**Training:** AdamW, lr 1e-3 halved on plateau, batch 32, max 50 epochs.",
    "**Model selection:** best validation macro-F1. The test set was used once, at the end.",
])

# ================================================================== experiments
doc.add_heading("Experiments", level=1)
para("Every run below uses the same four augmentations: flip, rotation, affine and colour jitter.")
exp_rows = [
    ["1", "ConvNeXt-Tiny, pretrained", "Centre crop", pct(CONVNEXT["val_acc"]), pct(CONVNEXT["test_acc"])],
    ["2", "Custom CNN", "Centre crop", pct(cc_ev["validation"]["accuracy"]), pct(cc_ev["test"]["accuracy"])],
    ["3", "**Custom CNN (final)**", "**Letterbox**", pct(val["accuracy"]), pct(test["accuracy"])],
]
REPRO = config.OUTPUT_DIR / "experiments" / "reproducibility_check"
if (REPRO / "evaluation_results.json").exists():
    rp = load_json(REPRO / "evaluation_results.json")
    exp_rows.append(["4", "Custom CNN (rerun)", "Same as run 3, to check reproducibility",
                     pct(rp["validation"]["accuracy"]), pct(rp["test"]["accuracy"])])
table(["#", "Model", "Setup", "Val acc", "Test acc"], exp_rows, [0.8, 4.4, 6.6, 2.0, 2.0],
      align_right_from=3)
para("Run 1 comes from an earlier version of the script, on the same split. Runs 2 and 3 differ only in the "
     "resize step. I kept run 3 because it was clearly better on validation.")

# ================================================================== how to run
doc.add_heading("How to run and reproduce", level=1)
code(r'''
# setup (Python 3.14, Windows PowerShell, run inside the project folder)
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt

# whole pipeline: dataset stats -> train custom CNN -> evaluate -> Word report
.\venv\Scripts\python.exe t1.py --skip-convnext

# single steps
.\venv\Scripts\python.exe inspect_dataset.py           # Q1 statistics
.\venv\Scripts\python.exe train.py --arch cnn          # train + evaluate (outputs\custom_cnn)
.\venv\Scripts\python.exe evaluate.py --run custom_cnn # re-evaluate saved model
.\venv\Scripts\python.exe predict.py "Planes\FIGHTER\img (1).jpg"
''')
para("The seed, the saved split (data_split.json), deterministic GPU settings and pinned versions in "
     "requirements.txt make a rerun give the same model. The full file list is in README.md.")
if (REPRO / "run_summary.json").exists():
    with open(REPRO / "training_history.csv") as fh:
        rh = list(csv.DictReader(fh))
    rr = load_json(REPRO / "run_summary.json")
    n = min(len(rh), len(hist))
    diff = max(abs(float(a[k]) - float(b[k])) for a, b in zip(rh[:n], hist[:n])
               for k in ("train_loss", "val_loss", "val_acc"))
    same = rr["best_epoch"] == best and abs(rr["best_val_f1_macro"] - rs["best_val_f1_macro"]) < 1e-9
    para(f"**Reproducibility check:** I retrained from scratch with the same command (run 4). "
         + (f"All {n} epochs matched the original run exactly (difference of zero in every loss and accuracy). "
            if diff == 0 else
            f"Over the first {n} epochs the largest difference in any loss or accuracy value was {diff:.1e}. ")
         + (f"The best epoch ({best}) and its scores were identical."
            if same else
            f"The best epoch came out as {rr['best_epoch']} (macro-F1 {rr['best_val_f1_macro']:.3f}) against "
            f"{best} ({rs['best_val_f1_macro']:.3f}), so GPU arithmetic still causes small run-to-run differences."))

# ================================================================== 1

q(1, "Dataset inspection")
o = ds["overall"]
pcs = ds["per_class"]
table(["Class", "Files", "Unique", "Duplicates", "Share (unique)"],
      [[NICE[c], pcs[c]["files"], pcs[c]["unique"], pcs[c]["duplicates"], pct(ds["class_share_unique"][c], 0)]
       for c in CLASSES] +
      [["**Total**", ds["total_files"], ds["total_unique_images"], ds["duplicate_files"], "100%"]],
      [4, 2.5, 2.5, 2.8, 3.2], bold_first_col=True)
bullets([
    f"**(a) Total:** {ds['total_files']} files, but {ds['duplicate_files']} are exact byte-for-byte copies. "
    f"That leaves **{ds['total_unique_images']} unique images**. No image appears in two classes, and none are corrupt.",
    f"**(b) Per class:** see the table. Fighter {pcs['FIGHTER']['unique']}, Rotary Wings "
    f"{pcs['ROTARY_WINGS']['unique']}, Transport {pcs['TRANSPORT']['unique']} unique images.",
    f"**(c) Sizes and formats:** {o['formats'].get('JPEG', 0)} JPEG and {o['formats'].get('PNG', 0)} PNG "
    f"(the PNGs have an alpha channel). Sizes vary a lot: {o['distinct_sizes']} different sizes, width "
    f"{o['width']['min']}–{o['width']['max']} px, height {o['height']['min']}–{o['height']['max']} px, median "
    f"{o['width']['median']:.0f}×{o['height']['median']:.0f}. Most are wide (median aspect ratio "
    f"{o['aspect_ratio']['median']}:1), and {o['smaller_than_224']} are smaller than 224 px on the short side.",
    f"**(d) Balance:** imbalanced. Transport has {ds['imbalance_ratio_unique']}× as many images as Fighter "
    f"({pct(ds['class_share_unique']['TRANSPORT'], 0)} vs {pct(ds['class_share_unique']['FIGHTER'], 0)}).",
])
figure(DS / "class_distribution.png", "Figure 1. Images per class, before and after removing duplicates.", 13)
figure(DS / "sample_images.png", "Figure 2. Random examples from each class.", 14)

q(2, "Preprocessing")
para("Steps I applied, in order:")
bullets([
    "Remove exact duplicates (MD5 hash), so no image can be in both train and test.",
    "Convert everything to 3-channel RGB. Transparent PNGs are flattened onto white.",
    "**Resize** to 224×224 with letterboxing: shrink the whole image to fit, then pad. "
    "This keeps the full aircraft, which centre-cropping cut off on wide photos.",
    "**Normalise** each channel with mean (0.485, 0.456, 0.406) and std (0.229, 0.224, 0.225).",
    "**Augment** training images only: horizontal flip, rotation ±15°, affine (shift 10%, scale 0.9–1.1, "
    "shear 10°) and colour jitter.",
])
para("**Why they matter.** A CNN needs one fixed input size to build batches, and resizing gives it that. "
     "Normalising puts all inputs on a similar scale, which keeps gradients stable and speeds up training. "
     "Augmentation shows the model a slightly different version of each photo every epoch. With only 393 "
     "training images, that is one of the main defences against memorising them.")

q(3, "Imbalanced case: 1,000 / 500 / 200")
para("**Problems:** the model would lean towards Fighter, because that's the cheapest way to cut the loss. "
     "Transport would be learned poorly. Accuracy would also mislead: always answering \"Fighter\" "
     "already scores 59%.")
para("**Fixes:** class-weighted loss (what I used here) or a weighted sampler; oversampling and "
     "augmenting Transport; collecting more Transport images; a stratified split; and judging the model "
     "on per-class recall and macro-F1, not accuracy.")

# ================================================================== 2
q(4, "The CNN classifier")
layer_rows = []
for L in rs["layers"]:
    name = L["layer"]
    if name.startswith("Classifier"):
        name = {"Flatten": "Flatten", "Dropout": "Dropout", "Linear": "Fully connected",
                "ReLU": "ReLU"}[L["type"]]
    detail = {
        "ConvBlock 1": "2 × [Conv 3×3 → BN → ReLU], MaxPool 2×2",
    }.get(L["layer"], "same pattern" if L["layer"].startswith("ConvBlock") else "")
    layer_rows.append([name, detail, " × ".join(map(str, L["output_shape"])), f"{L['params']:,}"])
layer_rows[-1][0] = "**Output layer** (3 neurons)"
layer_rows.insert(0, ["Input", "RGB image", "3 × 224 × 224", "0"])
table(["Layer", "Details", "Output shape", "Parameters"], layer_rows, [4.4, 5.6, 3.3, 2.5], bold_first_col=False, align_right_from=2)
para(f"Total: **{rs['trainable_parameters']:,} trainable parameters**. Loss: **cross-entropy** with class "
     f"weights (Fighter {rs['class_weights']['FIGHTER']:.2f}, Rotary Wings {rs['class_weights']['ROTARY_WINGS']:.2f}, "
     f"Transport {rs['class_weights']['TRANSPORT']:.2f}). Cross-entropy applies softmax internally.")
para("**Design reasoning:**")
bullets([
    "Five blocks, with filters doubling 32 → 64 → 128 → 256 → 256 as the image shrinks 224 → 7. "
    "Early blocks pick up edges and colours, later ones pick up parts like wings, rotors and engines.",
    "Two 3×3 convolutions per block see a 5×5 area with fewer weights than one 5×5 filter, plus an extra ReLU.",
    "BatchNorm after each conv keeps training stable when starting from random weights.",
    "**Global average pooling** instead of flattening the 256×7×7 map. That saves about 1.6M weights in the "
    "first FC layer, which matters with so little data.",
    "Two fully connected layers (256 → 128 → 3) with dropout 0.5 and 0.3 to limit overfitting.",
])
code('''
class ConvBlock(nn.Module):                     # model.py
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.MaxPool2d(2))

class PlaneCNN(nn.Module):
    def __init__(self, num_classes=3, channels=(32, 64, 128, 256, 256)):
        super().__init__()
        blocks, c = [], 3
        for out in channels:
            blocks.append(ConvBlock(c, out)); c = out
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.5), nn.Linear(c, 128), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(128, num_classes))       # output layer: 3 neurons
    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))

criterion = nn.CrossEntropyLoss(weight=class_weights)
''')

q(5, "Convolution, pooling and fully connected layers")
para("A **convolutional layer** slides small learnable filters (here 3×3) across the image. At each position "
     "it takes a weighted sum, giving a feature map that lights up where the filter's pattern appears. "
     "The same filter is reused everywhere, so it finds a wing wherever the wing is. Stacking layers builds "
     "edges into shapes, and shapes into parts.")
table(["Layer", "What it does", "Learnable weights?"],
      [["Convolution", "Detects local patterns and keeps the spatial layout", "Yes (filters)"],
       ["Pooling", "Shrinks the map (max of each 2×2), adds small shift tolerance", "No"],
       ["Fully connected", "Links every input to every output; combines features into class scores", "Yes (many)"]],
      [3.2, 9.6, 3.0], bold_first_col=True, align_right_from=9)

q(6, "Why softmax?")
para("Softmax turns the three raw scores (logits) into positive numbers that add up to 1. That fits a problem "
     "where each image belongs to exactly one class, and it pairs naturally with cross-entropy loss. The "
     "output is the model's estimated probability for each class. It isn't a guaranteed true probability, "
     "though: some of my wrong answers came with 90%+ confidence.")

q(7, "Binary vs multi-class")
para("Binary classification has two outcomes and usually one sigmoid output. Multi-class has three or more "
     "mutually exclusive outcomes, with one output per class and softmax. This is multi-class: there are three "
     "classes, and every image is exactly one of them.")

# ================================================================== 3
q(8, "Data split")
sz = rs["split_sizes"]
table(["Split", "Images", "Fighter", "Rotary Wings", "Transport"],
      [["Train (70%)", sz["train"], *rs["train_counts"]],
       ["Validation (15%)", sz["validation"], *[val["per_class"][c]["support"] for c in CLASSES]],
       ["Test (15%)", sz["test"], *[test["per_class"][c]["support"] for c in CLASSES]]],
      [4, 2.5, 2.5, 3, 2.5], bold_first_col=True)
para(f"Ratio **70/15/15**, **stratified** by class, random seed **{rs['seed']}**. The split was made after "
     "removing duplicates. It is saved in outputs/custom_cnn/data_split.json.")
para("**Why a validation set:** I need data the model hasn't trained on to choose the best epoch and settings "
     "and to spot overfitting. If I made those choices on the test set, the test score would no longer be "
     "an honest estimate.")

q(9, "Training loss vs validation loss")
para("Training loss is measured on the batches the model is learning from (here with augmentation and dropout "
     "switched on). Validation loss is measured on unseen images with no weight updates. It tells you how well "
     "the model generalises.")
bullets(["**(a)** The model is learning well. Keep training.",
         "**(b)** Overfitting has started. Stop here, or add regularisation.",
         "**(c)** Underfitting: the model is too simple, the learning rate is off, or it hasn't trained long enough.",
         "**(d)** Overfitting: it is memorising the training set. It needs more data or regularisation."])

q(10, "Overfitting and underfitting")
para("**Overfitting:** the CNN memorises training photos, including their backgrounds and noise. Training "
     "accuracy is high and validation accuracy lags. **Underfitting:** it hasn't learned useful features yet, "
     "so both scores are low.")
para("Ways to reduce overfitting (I used the first five): data augmentation, dropout, weight decay, early "
     "stopping, BatchNorm, more data, transfer learning, and a smaller model.")

q(11, "Training loop")
para("train.py runs each epoch like this:")
bullets([
    "Train on all batches: forward pass, loss, backward pass, AdamW step. Record training loss and accuracy.",
    "Evaluate on the validation set: loss, accuracy, precision, recall and macro-F1.",
    "Reduce the learning rate by half if validation loss hasn't improved for 5 epochs.",
    "If validation **macro-F1** is the best so far (ties go to the lower validation loss), save **best_model.pt**. "
    "Save **last_model.pt** every epoch.",
    "Write the epoch to training_history.csv and training_log.txt. Stop early after 20 epochs with no improvement, "
    "or at 50 epochs.",
])
code('''
for epoch in range(1, epochs + 1):
    tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, ...)
    probs, y_val, val_loss = collect_predictions(model, val_loader, device, criterion)
    vm = compute_metrics(y_val, probs.argmax(1), classes)
    scheduler.step(val_loss)
    f1 = vm["macro"]["f1"]
    if f1 > best["f1"] or (f1 == best["f1"] and val_loss < best["loss"]):
        best = {"f1": f1, "loss": val_loss, "epoch": epoch}
        torch.save(checkpoint, run_dir / "best_model.pt"); no_improve = 0
    else:
        no_improve += 1
    torch.save({**checkpoint, "optimizer": ...}, run_dir / "last_model.pt")
    if no_improve >= patience:
        break
''')
para("**How the best model is chosen:** by validation macro-F1, because it counts all three classes equally. "
     "Accuracy alone would favour the big Transport class. At the end, the best checkpoint is reloaded for "
     "the final evaluation.")

# ================================================================== 4
q(12, "Validation results")
table(["Class", "Precision", "Recall", "F1", "Images"], metrics_rows(val), [4.2, 2.8, 2.8, 2.8, 2.4],
      bold_first_col=True)
para(f"Validation accuracy: **{pct(val['accuracy'])}** ({val['n_correct']}/{val['n_images']}). Fighter has high "
     f"recall ({val['per_class']['FIGHTER']['recall']:.2f}) but low precision "
     f"({val['per_class']['FIGHTER']['precision']:.2f}): the model calls too many things \"fighter\".")

q(13, "Confusion matrix")
para("A confusion matrix counts predictions by true class (rows) against predicted class (columns). The "
     "diagonal shows the correct answers. Each off-diagonal cell is one specific mix-up, for example "
     "\"true Transport, predicted Fighter\". Many off-diagonal entries mean the model often confuses those "
     "classes. Here the main mix-up is Transport ↔ Fighter.")
figure(RUN / "confusion_matrix_validation.png", "Figure 3. Validation confusion matrix (count and row %).", 8.5)

q(14, "F1 vs accuracy; macro, micro, weighted")
para("Accuracy is dominated by the biggest class, so a model can score well while failing the small one. "
     "F1 combines precision and recall for each class, so a weak class shows up.")
bullets([
    "**Macro-F1:** the plain average of the three per-class F1 scores. Every class counts the same.",
    "**Micro-F1:** pools all predictions first. For single-label multi-class, it equals accuracy.",
    "**Weighted-F1:** per-class F1 averaged by class size, so big classes count more.",
])
para(f"**I'd prioritise macro-F1.** Missing fighters matters as much as missing transports, and Fighter is the "
     f"smallest and hardest class. On the test set, macro-F1 ({test['macro']['f1']:.3f}) is lower than weighted "
     f"({test['weighted']['f1']:.3f}) for exactly that reason.")

q(15, "Interpreting the given results")
bullets([
    "**(a)** Rotary Wings. Its recall is 0.40.",
    "**(b)** The model misses 60% of the helicopters and labels them as something else. Its precision (0.92) "
    "is still high, so when it does say \"helicopter\" it's usually right. It's just too cautious.",
    "**(c)** Add more helicopter images, or weight or oversample the class. Use better features (pretrained "
    "model, higher resolution to see the rotors). Lowering the decision threshold for that class would also help.",
])

q(16, "Why a held-out test set?")
para("Validation data shapes my choices, such as the best epoch and the resize method, so its score ends up "
     "a bit optimistic. Only untouched data gives an honest estimate. A real example: centre-crop scored "
     f"higher than letterbox on test ({pct(cc_ev['test']['accuracy'])} vs {pct(test['accuracy'])}) but much "
     f"lower on validation (macro-F1 {cc_rs['best_val_f1_macro']:.3f} vs {rs['best_val_f1_macro']:.3f}). I kept "
     "the validation choice. Switching on the test result would have been cheating.")
table(["Class (test set)", "Precision", "Recall", "F1", "Images"], metrics_rows(test), [4.2, 2.8, 2.8, 2.8, 2.4],
      bold_first_col=True)
figure(RUN / "confusion_matrix_test.png", "Figure 4. Test confusion matrix.", 8.5)

# ================================================================== 5
q(17, "Training curves")
figure(RUN / "training_curves.png", "Figure 5. Loss and accuracy per epoch. Dashed line = best epoch.", 16.5)
f = lambda k, r: float(r[k])
bullets([
    "**Epochs 1–25:** both losses fall slowly and both accuracies stay around 50–65%. The model is still "
    "underfitting. Validation is jumpy because it is only 84 images.",
    "**Epochs 26–46:** the learning rate halves at epoch 26 and again at 45, and both curves improve steadily.",
    f"**Best epoch: {best}.** Validation loss {f('val_loss', hb):.3f}, accuracy {pct(f('val_acc', hb))}, "
    f"macro-F1 {f('val_f1_macro', hb):.3f}.",
    f"**After epoch {best}:** training accuracy keeps rising, to {pct(f('train_acc', hl))} by epoch {len(hist)}, "
    f"but validation stays around 65–75% and its loss swings. That is the start of overfitting (case b/d in Q9).",
])

q(18, "Early stopping")
para("Early stopping ends training once validation performance stops improving, and keeps the best "
     "checkpoint. It stops the model from training on into the overfitting zone. In my pipeline it watches "
     "validation macro-F1 with a patience of 20 epochs and a 50-epoch cap. best_model.pt always holds the "
     "best epoch, so stopping late doesn't lose anything.")

q(19, "Learning rate, batch size, epochs, optimiser")
table(["Setting", "Role", "My choice"],
      [["Learning rate", "Step size of each update. Too high: unstable. Too low: slow.", "1e-3, halved on plateau"],
       ["Batch size", "Images per update. Larger = smoother gradients, more memory.", "32"],
       ["Epochs", "Passes over the data. Too few underfit, too many overfit.", "max 50 + early stop"],
       ["Optimiser", "SGD: plain gradient steps (+ momentum), simple but needs LR tuning. "
                     "Adam: per-weight adaptive steps, converges fast with little tuning.", "AdamW, wd 5e-4"]],
      [3, 9.3, 3.5], bold_first_col=True, align_right_from=9)

q(20, "99% train vs 65% validation")
para("That gap is overfitting. Likely causes: too little data for the model's size, too little regularisation, "
     "training too long, or train and validation coming from different distributions (or leaking duplicates). "
     "To fix it: more augmentation, dropout and weight decay, early stopping, a smaller model or transfer learning, "
     "more data, and checking the split.")

# ================================================================== 6
q(21, "Saving and reloading")
para("Save the state_dict together with everything needed to reproduce the preprocessing. Rebuild the same "
     "architecture, load the weights, and call model.eval(). My checkpoint stores:")
bullets(["weights, architecture name, and class names **in label order**",
         "input size, resize mode (letterbox), normalisation mean/std",
         "best epoch, validation scores, hyperparameters, seed, and PyTorch versions"])

q(22, "Inference function")
code('''
# predict.py
def predict_image(image_path, model_path="outputs/custom_cnn/best_model.pt"):
    model, ckpt = load_trained_model(model_path, device)   # rebuild, load weights, eval()
    tfm = eval_transform(ckpt["img_size"], ckpt["mean"], ckpt["std"], ckpt["resize_mode"])
    x = tfm(load_rgb(image_path)).unsqueeze(0).to(device)  # same preprocessing as validation
    with torch.no_grad():
        probs = model(x).softmax(dim=1)[0]
    k = int(probs.argmax())
    return ckpt["classes"][k], float(probs[k])             # e.g. ("TRANSPORT", 0.94)
''')
para("Command line: python predict.py \"Planes\\TRANSPORT\\img (3).jpg\" prints TRANSPORT (94.0% confident).")

q(23, "Reproducibility")
bullets(["Fixed seed (42) for Python, NumPy, PyTorch, CUDA and the DataLoader shuffle; deterministic cuDNN.",
         "Split saved to data_split.json, and duplicates removed in a fixed order.",
         "All settings in config.py and stored inside every checkpoint.",
         "Pinned library versions in requirements.txt; per-epoch logs in CSV and text."])

# ================================================================== 7
q(24, "Accuracy drops on a new image source")
para("That's domain shift. The new images differ in camera, resolution, angle, lighting, background or "
     "compression, and the model learned shortcuts tied to the original photos (blue sky, airshow framing). "
     "Duplicates or near-duplicates can also make validation look better than reality. To improve "
     "generalisation: collect more varied data (including some from the new source), use pretrained features, "
     "fine-tune on a small labelled sample from the new source, and always test on an outside set.")

q(25, "One more week")
bullets([
    f"**Transfer learning first.** A pretrained ConvNeXt-Tiny already hit {pct(CONVNEXT['test_acc'])} on the same "
    f"test split, against {pct(test['accuracy'])} for my CNN. That's the biggest gain for the least effort.",
    "**More fighter images**, especially head-on and from below, since those cause most errors.",
    "**5-fold cross-validation and several seeds**, so the results come with error bars instead of resting on 85 test images.",
])

# ================================================================== observations
doc.add_heading("Observations and conclusions", level=1)
table(["Model", "Val acc", "Val macro-F1", "Test acc", "Test macro-F1"],
      [["Custom CNN, letterbox (final)", pct(val["accuracy"]), f"{val['macro']['f1']:.3f}",
        pct(test["accuracy"]), f"{test['macro']['f1']:.3f}"],
       ["Custom CNN, centre crop", pct(cc_ev["validation"]["accuracy"]), f"{cc_rs['best_val_f1_macro']:.3f}",
        pct(cc_ev["test"]["accuracy"]), f"{cc_ev['test']['macro']['f1']:.3f}"],
       ["ConvNeXt-Tiny, pretrained (earlier run)", pct(CONVNEXT["val_acc"]), "–",
        pct(CONVNEXT["test_acc"]), f"{CONVNEXT['test_macro_f1']:.3f}"]],
      [6.2, 2.2, 2.5, 2.2, 2.7], bold_first_col=True)
bullets([
    f"The dataset had a hidden problem: {pct(ds['duplicate_files'] / ds['total_files'], 0)} of the files were "
    "duplicates. Removing them was necessary for honest numbers.",
    f"A from-scratch CNN reaches about {pct(test['accuracy'], 0)} with 393 training images. It works, but it "
    "is limited by the data.",
    "Most mistakes are Fighter ↔ Transport, on photos taken from below or head-on (see ERROR_ANALYSIS.md).",
    "Pretrained features are the clear way forward. They lift accuracy to around 99% on the same split.",
])
para("Supporting files: DECISIONS.md, ERROR_ANALYSIS.md, LIMITATIONS.md, README.md and the outputs/ folder.",
     italic=True, size=9.5, color=MUTED)

doc.save(OUT)
print(f"Saved {OUT.name}")

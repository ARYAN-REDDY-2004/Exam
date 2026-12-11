"""
Dataset inspection (Q1): image counts per class, duplicates, formats, colour modes,
dimensions and class balance. Writes to outputs/dataset/.

    python inspect_dataset.py
"""
from collections import Counter

import numpy as np

import config
from data import scan_dataset
from plots import plot_class_distribution, plot_sample_grid
from utils import save_json


def describe(values):
    v = np.asarray(values)
    return {"min": int(v.min()), "max": int(v.max()), "mean": round(float(v.mean()), 1),
            "median": float(np.median(v))}


def main():
    out = config.DATASET_OUT
    out.mkdir(parents=True, exist_ok=True)
    classes, records, unreadable = scan_dataset()
    uniq = [r for r in records if r.duplicate_of is None]

    per_class = {}
    for i, c in enumerate(classes):
        rs = [r for r in records if r.label == i]
        us = [r for r in rs if r.duplicate_of is None]
        per_class[c] = {
            "files": len(rs), "unique": len(us), "duplicates": len(rs) - len(us),
            "extensions": dict(Counter(r.path.suffix.lower() for r in rs)),
            "formats": dict(Counter(r.fmt for r in rs)),
            "colour_modes": dict(Counter(r.mode for r in rs)),
            "width": describe([r.width for r in us]), "height": describe([r.height for r in us]),
        }

    # duplicates that sit under two different class folders would be label noise
    by_md5 = {}
    for r in records:
        by_md5.setdefault(r.md5, set()).add(r.label)
    cross_class = sum(1 for s in by_md5.values() if len(s) > 1)

    ws, hs = [r.width for r in uniq], [r.height for r in uniq]
    aspect = [w / h for w, h in zip(ws, hs)]
    unique_counts = [per_class[c]["unique"] for c in classes]
    summary = {
        "classes": classes,
        "total_files": len(records),
        "total_unique_images": len(uniq),
        "duplicate_files": len(records) - len(uniq),
        "cross_class_duplicates": cross_class,
        "unreadable_files": [str(p) for p in unreadable],
        "per_class": per_class,
        "overall": {
            "extensions": dict(Counter(r.path.suffix.lower() for r in records)),
            "formats": dict(Counter(r.fmt for r in records)),
            "colour_modes": dict(Counter(r.mode for r in records)),
            "width": describe(ws), "height": describe(hs),
            "aspect_ratio": {"min": round(min(aspect), 2), "max": round(max(aspect), 2),
                             "median": round(float(np.median(aspect)), 2)},
            "distinct_sizes": len(set(zip(ws, hs))),
            "most_common_sizes": [[f"{w}x{h}", n] for (w, h), n in Counter(zip(ws, hs)).most_common(5)],
            "smaller_than_224": sum(1 for w, h in zip(ws, hs) if min(w, h) < 224),
        },
        "imbalance_ratio_unique": round(max(unique_counts) / min(unique_counts), 2),
        "class_share_unique": {c: round(n / len(uniq), 3) for c, n in zip(classes, unique_counts)},
    }
    save_json(summary, out / "dataset_summary.json")

    plot_class_distribution(classes, [per_class[c]["files"] for c in classes], unique_counts,
                            out / "class_distribution.png")
    rng = np.random.default_rng(config.SEED)
    samples = {}
    for i, c in enumerate(classes):
        paths = [r.path for r in uniq if r.label == i]
        samples[c] = [paths[j] for j in rng.choice(len(paths), size=5, replace=False)]
    plot_sample_grid(samples, out / "sample_images.png")

    o = summary["overall"]
    print(f"Found {summary['total_files']} image files in {len(classes)} classes "
          f"({summary['total_unique_images']} unique, {summary['duplicate_files']} exact duplicates, "
          f"{cross_class} duplicated across classes, {len(unreadable)} unreadable).")
    for c in classes:
        pc = per_class[c]
        print(f"  {c:<13} {pc['files']:>4} files, {pc['unique']:>4} unique  "
              f"({summary['class_share_unique'][c]:.0%} of unique images)")
    print(f"Formats: {o['formats']}  |  colour modes: {o['colour_modes']}")
    print(f"Width {o['width']['min']}-{o['width']['max']} px (median {o['width']['median']:.0f}), "
          f"height {o['height']['min']}-{o['height']['max']} px (median {o['height']['median']:.0f}), "
          f"{o['distinct_sizes']} different sizes")
    print(f"Largest/smallest class ratio: {summary['imbalance_ratio_unique']}  ->  "
          f"{'imbalanced' if summary['imbalance_ratio_unique'] >= 1.5 else 'roughly balanced'}")
    print(f"Saved to {out.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()

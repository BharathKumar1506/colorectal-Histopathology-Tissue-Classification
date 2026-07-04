"""
audit_datasets.py  (Tasks 1-9 + CSV preparation)

Walks every dataset folder, reads each image, and records:
  image_path, dataset_name, split, class_name, class_id,
  width, height, channels, file_hash (SHA256), phash, is_locked_test

It also:
  - flags corrupt / unreadable images
  - flags non-RGB images
  - writes one CSV per dataset
  - writes a combined master CSV (used by the duplicate audit)
  - writes dataset_audit_summary.csv
  - prints the Dataset-description table and per-dataset Class-distribution table

Run:  python audit_datasets.py
"""

import hashlib
import csv
from collections import defaultdict

import imagehash
import pandas as pd
from PIL import Image
from tqdm import tqdm

from config import DATASETS, OUT_DIR, IMG_EXTS


def sha256_of_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def build_class_id_map(folder):
    """class_id is assigned deterministically from sorted class-folder names."""
    classes = sorted([p.name for p in folder.iterdir() if p.is_dir()])
    return {c: i for i, c in enumerate(classes)}


def audit_one_dataset(name, info):
    folder = info["folder"]
    if not folder.exists():
        print(f"[WARN] folder not found, skipping: {folder}")
        return [], []

    class_id_map = build_class_id_map(folder)
    records, problems = [], []

    image_paths = [p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS]
    for path in tqdm(image_paths, desc=f"Auditing {name}"):
        class_name = path.parent.name
        try:
            with Image.open(path) as im:
                im.verify()                      # detect corrupt files
            with Image.open(path) as im:         # reopen after verify()
                width, height = im.size
                mode = im.mode
                channels = len(im.getbands())
                fmt = im.format
                phash = str(imagehash.phash(im.convert("RGB")))
        except Exception as e:                   # corrupt / unreadable
            problems.append({"image_path": str(path), "dataset_name": name,
                             "issue": "corrupt_or_unreadable", "detail": str(e)})
            continue

        if mode != "RGB":
            problems.append({"image_path": str(path), "dataset_name": name,
                             "issue": "non_rgb", "detail": f"mode={mode}"})

        records.append({
            "image_path": str(path),
            "dataset_name": name,
            "split": info["split"],
            "class_name": class_name,
            "class_id": class_id_map.get(class_name, -1),
            "width": width,
            "height": height,
            "channels": channels,
            "file_format": fmt,
            "file_hash": sha256_of_file(path),
            "phash": phash,
            "is_locked_test": info["is_locked_test"],
        })
    return records, problems


def main():
    all_records, all_problems = [], []

    # Map dataset -> output CSV filename (per the assignment)
    per_dataset_csv = {
        "NCT-CRC-HE-100K": "nct_crc_full_pool.csv",   # split later into train/val
        "CRC-VAL-HE-7K":   "crc_val_locked_test.csv",
        "CRC-5000":        "crc5000_benchmark.csv",
        "NCT-NONORM":      "nct_nonorm_bias_audit.csv",
    }

    for name, info in DATASETS.items():
        recs, probs = audit_one_dataset(name, info)
        all_records.extend(recs)
        all_problems.extend(probs)
        if recs:
            cols = list(recs[0].keys())
            pd.DataFrame(recs)[cols].to_csv(OUT_DIR / per_dataset_csv[name], index=False)
            print(f"  wrote {per_dataset_csv[name]}  ({len(recs)} images)")

    if not all_records:
        print("No images found. Check DATA_ROOT in config.py.")
        return

    master = pd.DataFrame(all_records)
    master.to_csv(OUT_DIR / "all_images_audit.csv", index=False)

    # ---- corrupt / non-RGB report -----------------------------------
    pd.DataFrame(all_problems).to_csv(OUT_DIR / "image_problems_report.csv", index=False)
    print(f"\nProblem images (corrupt or non-RGB): {len(all_problems)}  "
          f"-> image_problems_report.csv")

    # ---- dataset description table ----------------------------------
    desc_rows = []
    for name in master["dataset_name"].unique():
        sub = master[master["dataset_name"] == name]
        desc_rows.append({
            "Dataset name": name,
            "Total Images": len(sub),
            "Classes": sub["class_name"].nunique(),
            "Use for": DATASETS[name]["role"],
        })
    desc = pd.DataFrame(desc_rows)
    desc.to_csv(OUT_DIR / "dataset_description_table.csv", index=False)
    print("\n=== Dataset description table ===")
    print(desc.to_string(index=False))

    # ---- class distribution table -----------------------------------
    dist_rows = []
    for name in master["dataset_name"].unique():
        sub = master[master["dataset_name"] == name]
        total = len(sub)
        for cname, cnt in sub["class_name"].value_counts().sort_index().items():
            cid = sub[sub["class_name"] == cname]["class_id"].iloc[0]
            dist_rows.append({
                "Dataset name": name,
                "Class name": cname,
                "Class ID": cid,
                "Image count": int(cnt),
                "Percentage": round(100.0 * cnt / total, 2),
            })
    dist = pd.DataFrame(dist_rows)
    dist.to_csv(OUT_DIR / "class_distribution_table.csv", index=False)
    print("\n=== Class distribution table (head) ===")
    print(dist.to_string(index=False))

    # ---- audit summary ----------------------------------------------
    summ_rows = []
    for name in master["dataset_name"].unique():
        sub = master[master["dataset_name"] == name]
        summ_rows.append({
            "dataset_name": name,
            "total_images": len(sub),
            "num_classes": sub["class_name"].nunique(),
            "img_widths": sorted(sub["width"].unique().tolist()),
            "img_heights": sorted(sub["height"].unique().tolist()),
            "channels": sorted(sub["channels"].unique().tolist()),
            "formats": sorted(sub["file_format"].dropna().unique().tolist()),
            "non_rgb_count": int((sub["channels"] != 3).sum()),
            "is_locked_test": DATASETS[name]["is_locked_test"],
        })
    pd.DataFrame(summ_rows).to_csv(OUT_DIR / "dataset_audit_summary.csv", index=False)
    print("\nWrote dataset_audit_summary.csv")
    print("Audit complete.")


if __name__ == "__main__":
    main()

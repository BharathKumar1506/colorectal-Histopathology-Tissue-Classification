"""
duplicate_audit.py  (Tasks 12-15)

Detects duplicates that could leak the locked test set:
  - EXACT duplicates  : identical SHA256 file_hash
  - NEAR duplicates   : perceptual-hash (pHash) Hamming distance <= PHASH_THRESHOLD

Checks WITHIN and ACROSS all datasets/splits, then flags any match that crosses
into the locked external test (CRC-VAL-HE-7K) or between train and val as a
leakage risk.

Output: duplicate_audit.csv  +  leakage_risk_report.txt

A BK-tree is used so the near-duplicate search scales to ~120k images instead of
doing all O(n^2) pairwise comparisons.

Run AFTER split_train_val.py:  python duplicate_audit.py
"""

import itertools
from collections import defaultdict

import imagehash
import pandas as pd

from config import OUT_DIR, PHASH_THRESHOLD


# ----------------------------------------------------------------------
# BK-tree for fast Hamming-distance neighbour search on 64-bit pHashes
# ----------------------------------------------------------------------
class BKTree:
    def __init__(self):
        self.tree = None

    def add(self, key, payload):
        node = (key, payload, {})
        if self.tree is None:
            self.tree = node
            return
        cur = self.tree
        while True:
            d = key - cur[0]                      # imagehash defines __sub__ = Hamming
            child = cur[2].get(d)
            if child is None:
                cur[2][d] = node
                return
            cur = child

    def query(self, key, max_dist):
        if self.tree is None:
            return []
        results, stack = [], [self.tree]
        while stack:
            node = stack.pop()
            d = key - node[0]
            if d <= max_dist:
                results.append((d, node[1]))
            for edge, child in node[2].items():
                if d - max_dist <= edge <= d + max_dist:
                    stack.append(child)
        return results


def load_all():
    """Load every per-split CSV that exists and concatenate."""
    files = [
        "nct_crc_train.csv",
        "nct_crc_val.csv",
        "crc_val_locked_test.csv",
        "crc5000_benchmark.csv",
        "nct_nonorm_bias_audit.csv",
    ]
    frames = []
    for f in files:
        p = OUT_DIR / f
        if p.exists():
            frames.append(pd.read_csv(p))
    if not frames:
        raise SystemExit("No split CSVs found. Run audit + split first.")
    return pd.concat(frames, ignore_index=True)


def leakage_risk(split1, split2, locked1, locked2):
    """A match is risky if it links the locked test to anything, or train<->val."""
    if locked1 or locked2:
        return "HIGH (touches locked external test)"
    pair = {split1, split2}
    if pair == {"train", "val"}:
        return "HIGH (train/val overlap)"
    if split1 != split2:
        return "MEDIUM (cross-split duplicate)"
    return "LOW (same-split duplicate)"


def main():
    df = load_all().reset_index(drop=True)
    rows = []

    # ---------------- EXACT duplicates (SHA256) ----------------------
    by_hash = defaultdict(list)
    for i, r in df.iterrows():
        by_hash[r["file_hash"]].append(i)
    for idxs in by_hash.values():
        if len(idxs) < 2:
            continue
        for a, b in itertools.combinations(idxs, 2):
            ra, rb = df.loc[a], df.loc[b]
            rows.append({
                "Dataset 1": ra["dataset_name"], "Dataset 2": rb["dataset_name"],
                "Image path 1": ra["image_path"], "Image path 2": rb["image_path"],
                "Class 1": ra["class_name"], "Class 2": rb["class_name"],
                "Hash type": "SHA256 (exact)", "Hamming distance": 0,
                "Leakage risk": leakage_risk(ra["split"], rb["split"],
                                             ra["is_locked_test"], rb["is_locked_test"]),
            })

    # ---------------- NEAR duplicates (pHash via BK-tree) ------------
    tree = BKTree()
    for i, r in df.iterrows():
        tree.add(imagehash.hex_to_hash(r["phash"]), i)

    seen = set()
    for i, r in df.iterrows():
        key = imagehash.hex_to_hash(r["phash"])
        for dist, j in tree.query(key, PHASH_THRESHOLD):
            if j == i or dist == 0:        # skip self and exact (already handled)
                continue
            pair = (min(i, j), max(i, j))
            if pair in seen:
                continue
            seen.add(pair)
            ra, rb = df.loc[i], df.loc[j]
            rows.append({
                "Dataset 1": ra["dataset_name"], "Dataset 2": rb["dataset_name"],
                "Image path 1": ra["image_path"], "Image path 2": rb["image_path"],
                "Class 1": ra["class_name"], "Class 2": rb["class_name"],
                "Hash type": "pHash (near)", "Hamming distance": int(dist),
                "Leakage risk": leakage_risk(ra["split"], rb["split"],
                                             ra["is_locked_test"], rb["is_locked_test"]),
            })

    audit = pd.DataFrame(rows)
    audit.to_csv(OUT_DIR / "duplicate_audit.csv", index=False)

    # ---------------- leakage report ---------------------------------
    high = audit[audit["Leakage risk"].str.startswith("HIGH")] if len(audit) else audit
    lines = [
        "DUPLICATE / LEAKAGE AUDIT REPORT",
        "=" * 40,
        f"Total duplicate/near-duplicate pairs found : {len(audit)}",
        f"HIGH-risk pairs (leakage)                  : {len(high)}",
        "",
    ]
    if len(high):
        lines.append("HIGH-RISK PAIRS (must be resolved before training):")
        for _, r in high.iterrows():
            lines.append(f"  [{r['Hash type']}, d={r['Hamming distance']}] "
                         f"{r['Dataset 1']} <-> {r['Dataset 2']}  "
                         f"({r['Image path 1']}  /  {r['Image path 2']})")
    else:
        lines.append("No HIGH-risk leakage detected. Locked test set is clean.")
    (OUT_DIR / "leakage_risk_report.txt").write_text("\n".join(lines))

    print("\n".join(lines))
    print(f"\nWrote duplicate_audit.csv and leakage_risk_report.txt")


if __name__ == "__main__":
    main()

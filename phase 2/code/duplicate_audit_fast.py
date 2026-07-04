"""
duplicate_audit_fast.py  (Tasks 12-15)  -- LEAKAGE-FOCUSED, FAST

The goal of this audit is to detect LEAKAGE, i.e. whether any image in the
training pool also appears (exactly or as a near-duplicate) in:
  - the locked external test  (CRC-VAL-HE-7K)   <- the critical one
  - the secondary benchmark   (CRC-5000)

So instead of an all-vs-all search over 212k images (which is dominated by the
NCT vs NONORM identical-image clusters and takes hours), we:

  1. EXACT check (SHA256) across everything  -- cheap, catches identical files.
  2. NEAR-dup (pHash): build a BK-tree from the NCT train+val pool ONLY, then
     query just the locked test and benchmark images against it (~12k queries).

This answers the leakage question directly and runs in well under a minute.
NCT vs NONORM is the same source data by design and is not a leakage risk, so
it is intentionally not part of the near-duplicate search.

Output: duplicate_audit.csv  +  leakage_risk_report.txt
Run:    python duplicate_audit_fast.py
"""

import itertools
from collections import defaultdict

import imagehash
import pandas as pd
from tqdm import tqdm

from config import OUT_DIR, PHASH_THRESHOLD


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
            d = key - cur[0]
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


def load(name):
    p = OUT_DIR / name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def leakage_risk(s1, s2, locked1, locked2):
    if locked1 or locked2:
        return "HIGH (touches locked external test)"
    if {s1, s2} == {"train", "val"}:
        return "HIGH (train/val overlap)"
    if s1 != s2:
        return "MEDIUM (cross-split duplicate)"
    return "LOW (same-split duplicate)"


def main():
    train = load("nct_crc_train.csv")
    val = load("nct_crc_val.csv")
    test = load("crc_val_locked_test.csv")
    bench = load("crc5000_benchmark.csv")
    nonorm = load("nct_nonorm_bias_audit.csv")

    all_df = pd.concat([train, val, test, bench, nonorm], ignore_index=True)
    rows = []

    # ---------------- 1) EXACT duplicates (SHA256) -------------------
    print("Checking exact (SHA256) duplicates across all datasets...")
    by_hash = defaultdict(list)
    for i, h in enumerate(all_df["file_hash"]):
        by_hash[h].append(i)
    for idxs in by_hash.values():
        if len(idxs) < 2:
            continue
        for a, b in itertools.combinations(idxs, 2):
            ra, rb = all_df.loc[a], all_df.loc[b]
            rows.append({
                "Dataset 1": ra["dataset_name"], "Dataset 2": rb["dataset_name"],
                "Image path 1": ra["image_path"], "Image path 2": rb["image_path"],
                "Class 1": ra["class_name"], "Class 2": rb["class_name"],
                "Hash type": "SHA256 (exact)", "Hamming distance": 0,
                "Leakage risk": leakage_risk(ra["split"], rb["split"],
                                             ra["is_locked_test"], rb["is_locked_test"]),
            })

    # ---------------- 2) NEAR duplicates (leakage-focused) -----------
    pool = pd.concat([train, val], ignore_index=True)
    print(f"Building pHash BK-tree from NCT train+val pool ({len(pool)} images)...")
    tree = BKTree()
    for i in tqdm(range(len(pool)), desc="Indexing pool"):
        tree.add(imagehash.hex_to_hash(pool.at[i, "phash"]), i)

    queries = pd.concat([test, bench], ignore_index=True)
    print(f"Querying locked-test + benchmark against pool ({len(queries)} images)...")
    for qi in tqdm(range(len(queries)), desc="Leakage scan"):
        qrow = queries.loc[qi]
        key = imagehash.hex_to_hash(qrow["phash"])
        for dist, pj in tree.query(key, PHASH_THRESHOLD):
            if dist == 0:
                continue
            prow = pool.loc[pj]
            rows.append({
                "Dataset 1": qrow["dataset_name"], "Dataset 2": prow["dataset_name"],
                "Image path 1": qrow["image_path"], "Image path 2": prow["image_path"],
                "Class 1": qrow["class_name"], "Class 2": prow["class_name"],
                "Hash type": "pHash (near)", "Hamming distance": int(dist),
                "Leakage risk": leakage_risk(qrow["split"], prow["split"],
                                             qrow["is_locked_test"], prow["is_locked_test"]),
            })

    audit = pd.DataFrame(rows)
    audit.to_csv(OUT_DIR / "duplicate_audit.csv", index=False)

    high = audit[audit["Leakage risk"].str.startswith("HIGH")] if len(audit) else audit
    lines = [
        "DUPLICATE / LEAKAGE AUDIT REPORT",
        "=" * 40,
        f"Total duplicate/near-duplicate pairs found : {len(audit)}",
        f"HIGH-risk pairs (leakage)                  : {len(high)}",
        "",
        "Scope: exact-hash check across all datasets; near-duplicate (pHash) check",
        "of the locked test (CRC-VAL-HE-7K) and benchmark (CRC-5000) against the",
        "NCT train+val pool. NCT vs NONORM is excluded (same source by design).",
        "",
    ]
    if len(high):
        lines.append("HIGH-RISK PAIRS (resolve before training):")
        for _, r in high.iterrows():
            lines.append(f"  [{r['Hash type']}, d={r['Hamming distance']}] "
                         f"{r['Dataset 1']} <-> {r['Dataset 2']}")
    else:
        lines.append("No HIGH-risk leakage detected. Locked test set is clean.")
    (OUT_DIR / "leakage_risk_report.txt").write_text("\n".join(lines))

    print("\n".join(lines))
    print("\nWrote duplicate_audit.csv and leakage_risk_report.txt")


if __name__ == "__main__":
    main()

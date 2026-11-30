#!/usr/bin/env python3
"""Offline PPL correction: base-2 -> natural (exp).

The stored PPL values were computed as 2**(mean_natural_log_loss), which is a
base-2 error. PyTorch cross_entropy returns natural-log loss, so the correct
PPL is exp(mean_loss). Conversion: corrected = old ** (1/ln(2)).

This script does NOT load any model or run any forward pass. It only:
  1. Backs up the original JSON/CSV to a `.legacy` file (preserved, not deleted).
  2. Adds a `ppl_legacy_base2` field preserving the old value.
  3. Updates the `ppl` field to the corrected value.
  4. Updates the CSV `ppl` column accordingly.
"""
import csv
import json
import math
import os
import shutil

ROOT = "/workspace"
LN2 = math.log(2.0)


def convert_ppl(old):
    return old ** (1.0 / LN2)


def fix_long_context():
    jpath = os.path.join(ROOT, "experiment_results/cpu/long_context/long_context_benchmark.json")
    cpath = os.path.join(ROOT, "experiment_results/cpu/long_context/long_context_benchmark.csv")
    with open(jpath) as f:
        d = json.load(f)
    shutil.copyfile(jpath, jpath + ".legacy")
    if os.path.exists(cpath):
        shutil.copyfile(cpath, cpath + ".legacy")
    d["ppl_correction_note"] = (
        "PPL corrected from base-2 (2**mean_loss) to natural (exp(mean_loss)). "
        "Legacy base-2 values preserved under 'ppl_legacy_base2'. "
        "These are 4-window sampled PPL, NOT full validation PPL."
    )
    for r in d["results"]:
        r["ppl_legacy_base2"] = r["ppl"]
        r["ppl"] = convert_ppl(r["ppl"])
    with open(jpath, "w") as f:
        json.dump(d, f, indent=2)
    if os.path.exists(cpath):
        with open(cpath) as f:
            rows = list(csv.reader(f))
        hdr = rows[0]
        if "ppl" in hdr:
            pi = hdr.index("ppl")
            for row in rows[1:]:
                if pi < len(row) and row[pi]:
                    row[pi] = f"{convert_ppl(float(row[pi])):.4f}"
        with open(cpath, "w", newline="") as f:
            csv.writer(f).writerows(rows)
    print("long_context corrected:")
    for r in d["results"]:
        print(f"  L={r['context_length']}: {r['ppl_legacy_base2']:.4f} -> {r['ppl']:.4f}")


def fix_dense_moe():
    jpath = os.path.join(ROOT, "experiment_results/cpu/dense_moe/dense_moe_benchmark.json")
    cpath = os.path.join(ROOT, "experiment_results/cpu/dense_moe/dense_moe_benchmark.csv")
    with open(jpath) as f:
        d = json.load(f)
    shutil.copyfile(jpath, jpath + ".legacy")
    if os.path.exists(cpath):
        shutil.copyfile(cpath, cpath + ".legacy")
    d["ppl_correction_note"] = (
        "PPL corrected from base-2 (2**mean_loss) to natural (exp(mean_loss)). "
        "Legacy base-2 values preserved under 'ppl_legacy_base2'. "
        "These are 4-window sampled PPL, NOT full validation PPL."
    )
    for r in d["results"]:
        r["ppl_legacy_base2"] = r["ppl"]
        r["ppl"] = convert_ppl(r["ppl"])
    with open(jpath, "w") as f:
        json.dump(d, f, indent=2)
    if os.path.exists(cpath):
        with open(cpath) as f:
            rows = list(csv.reader(f))
        hdr = rows[0]
        if "ppl" in hdr:
            pi = hdr.index("ppl")
            for row in rows[1:]:
                if pi < len(row) and row[pi]:
                    row[pi] = f"{convert_ppl(float(row[pi])):.4f}"
        with open(cpath, "w", newline="") as f:
            csv.writer(f).writerows(rows)
    print("dense_moe corrected:")
    for r in d["results"]:
        print(f"  {r['model']}: {r['ppl_legacy_base2']:.4f} -> {r['ppl']:.4f}")


if __name__ == "__main__":
    fix_long_context()
    fix_dense_moe()
    print("DONE")

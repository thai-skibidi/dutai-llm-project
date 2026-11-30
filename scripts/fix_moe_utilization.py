#!/usr/bin/env python3
"""Correct the MoE expert-utilization fields in the dense_moe benchmark JSON/CSV.

The stored `expert_utilization_mean` field is a PER-LAYER mean (8 values: the
mean of the 4 experts within each of the 8 layers, from a single forward pass).
It is NOT a per-expert balance proof and must not be labeled as such.

This script (no model load, no forward pass):
  1. Computes per-expert means directly from the FULL training log
     (logs/moe4.jsonl): for each expert i, the mean of util[i] over all
     (record, layer) pairs.
  2. Renames the legacy field to `expert_utilization_per_layer_mean_legacy`
     (data preserved, clearly labeled).
  3. Adds `expert_utilization_per_expert` (4 values) + source metadata.
  4. Updates the CSV column header accordingly and adds a per-expert column.
"""
import csv
import json
import os

ROOT = "/workspace"
LOG = os.path.join(ROOT, "logs/moe4.jsonl")
JPATH = os.path.join(ROOT, "experiment_results/cpu/dense_moe/dense_moe_benchmark.json")
CPATH = os.path.join(ROOT, "experiment_results/cpu/dense_moe/dense_moe_benchmark.csv")


def compute_per_expert():
    sums = [0.0, 0.0, 0.0, 0.0]
    cnts = [0, 0, 0, 0]
    n_records = 0
    n_layers = 0
    with open(LOG) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            moe = d.get("moe")
            if not moe:
                continue
            n_records += 1
            for layer in moe:
                u = layer.get("util", [])
                n_layers += 1
                for i in range(4):
                    if i < len(u):
                        sums[i] += u[i]
                        cnts[i] += 1
    means = [sums[i] / cnts[i] if cnts[i] else None for i in range(4)]
    meta = {
        "source": "logs/moe4.jsonl (full training log)",
        "n_records": n_records,
        "n_layers_per_record": 8,
        "n_layer_expert_samples_per_expert": cnts[0],
        "method": "per-expert mean = mean of util[i] over all (record, layer) pairs",
        "overall_mean_pct": round(
            (sum(m for m in means if m is not None) / 4) * 100, 4
        ),
    }
    return means, meta


def main():
    means, meta = compute_per_expert()
    print("Per-expert means (fraction):", [round(m, 6) for m in means])
    print("Meta:", meta)

    # --- JSON ---
    with open(JPATH) as f:
        d = json.load(f)
    for r in d["results"]:
        if r.get("model") == "moe4":
            legacy = r.pop("expert_utilization_mean", None)
            if legacy is not None:
                r["expert_utilization_per_layer_mean_legacy"] = legacy
                r["expert_utilization_per_layer_mean_legacy_note"] = (
                    "PER-LAYER mean (mean of the 4 experts within each of the 8 "
                    "layers, single forward pass). NOT a per-expert balance proof."
                )
            r["expert_utilization_per_expert"] = [round(m, 6) for m in means]
            r["expert_utilization_per_expert_source"] = meta
    d["utilization_correction_note"] = (
        "expert_utilization_mean (8 per-layer values) was a per-layer mean, not a "
        "per-expert balance proof; renamed to expert_utilization_per_layer_mean_legacy. "
        "Per-expert balance is taken from the FULL training log "
        "(expert_utilization_per_expert, see source metadata)."
    )
    with open(JPATH, "w") as f:
        json.dump(d, f, indent=2)
    print("JSON updated")

    # --- CSV ---
    with open(CPATH) as f:
        rows = list(csv.reader(f))
    hdr = rows[0]
    if "expert_utilization_mean" in hdr:
        i = hdr.index("expert_utilization_mean")
        hdr[i] = "expert_utilization_per_layer_mean_legacy"
    # add per-expert column
    if "expert_utilization_per_expert" not in hdr:
        hdr.append("expert_utilization_per_expert")
        for row in rows[1:]:
            row.append("")
    # fill per-expert for the moe4 row
    for row in rows[1:]:
        if row and row[0] == "moe4":
            row[hdr.index("expert_utilization_per_expert")] = ";".join(
                f"{m:.4f}" for m in means
            )
    with open(CPATH, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print("CSV updated")


if __name__ == "__main__":
    main()

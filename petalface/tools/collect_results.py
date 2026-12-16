"""
Collect <runs>/<RUN>/metrics.json into paper-style tables with the paper numbers side by side.

  python tools/collect_results.py --runs /kaggle/working/runs --out results_petalface.xlsx
Produces one sheet / csv per table: T1, T3, T4, T5, IMP  (ours | paper | delta)
"""
import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiments import HQ_TARGETS, P, R, REUSE  # noqa: E402

TABLE_ROWS = {
    "T1": ["T1-PRE-COS", "T1-PRE-ARC", "T1-FFT-COS", "T1-FFT-ARC", "T1-LORA-COS", "T1-LORA-ARC",
           "T1-PETAL-COS", "T1-PETAL-ARC", "T1-REL-COS", "T1-REL-ARC", "T1-PRE-ARC12M", "T1-PETAL-ARC12M"],
    "T3": ["T1-PRE-COS", "T1-FFT-COS", "T3-ATT", "T3-ATT-MLP-PROJ-FEAT", "T3-ATT-MLP-PROJ-RED-FEAT",
           "T3-ATT-MLP-FEAT", "T3-ATT-FEAT"],
    "T4": ["T4-R2", "T4-R4", "T4-R8", "T4-R16", "T4-R32", "T4-R64", "T4-R128"],
    "T5": ["T1-PRE-COS", "T1-FFT-COS", "T5-BRISQUE", "T5-CNNIQA"],
    "IMP": ["T1-PETAL-COS", "IMP-P1a-UNIT", "IMP-P1b-SIGMOID", "IMP-P1c-CLIP", "IMP-P2-MEDIAN", "IMP-LR-4e-5",
            "T1-PETAL-ARC", "IMP-P1b-SIGMOID-ARC"],
}


def load(runs, rid):
    real = REUSE.get(rid, rid)
    p = os.path.join(runs, real, "metrics.json")
    return json.load(open(p)) if os.path.exists(p) else None


def row(runs, rid):
    m = load(runs, rid) or {}
    ref = P.get(rid) or P.get(REUSE.get(rid, ""), {}) or {}
    d = {"run": rid, "same_as": REUSE.get(rid, "")}
    tf = m.get("tinyface", {})
    for i, k in enumerate(("rank1", "rank5", "rank10")):
        d[f"TF-{k}"] = tf.get(k)
        d[f"TF-{k} (paper)"] = ref.get("tf", (None,) * 3)[i] if ref.get("tf") else None
        if d[f"TF-{k}"] is not None and d[f"TF-{k} (paper)"] is not None:
            d[f"TF-{k} (Δ)"] = round(d[f"TF-{k}"] - d[f"TF-{k} (paper)"], 2)
    hq = m.get("hq", {})
    for i, t in enumerate(HQ_TARGETS):
        d[t] = hq.get(t)
        if ref.get("hq"):
            d[f"{t} (paper)"] = ref["hq"][i]
    if hq:
        d["HQ-avg"] = round(sum(hq.values()) / len(hq), 2)
    d["note"] = R.get(rid, {}).get("note", "")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default="results_petalface.xlsx")
    args = ap.parse_args()
    with pd.ExcelWriter(args.out) as xw:
        for name, rows in TABLE_ROWS.items():
            df = pd.DataFrame([row(args.runs, r) for r in rows])
            df.to_excel(xw, sheet_name=name, index=False)
            df.to_csv(os.path.splitext(args.out)[0] + f"_{name}.csv", index=False)
            print(f"\n===== {name} =====")
            cols = [c for c in df.columns if c.startswith("TF-") or c in ("run", "HQ-avg")]
            print(df[cols].to_string(index=False))
    print("\nsaved", args.out)


if __name__ == "__main__":
    main()

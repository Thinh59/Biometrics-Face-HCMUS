# """
# Collect <runs>/<RUN>/metrics.json into paper-style tables with the paper numbers side by side.

#   python tools/collect_results.py --runs /kaggle/working/runs --out results_petalface.xlsx
# Produces one sheet / csv per table: T1, T3, T4, T5, IMP, OURS, XD  (ours | paper | delta)
# plus sheet SEEDS: mean ± std over <RUN>, <RUN>-s<seed>, ... (runs repeated with run_experiment.py --seed)
# """
# import argparse
# import glob
# import json
# import os
# import re
# import sys

# import pandas as pd

# sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# from experiments import HQ_TARGETS, P, R, REUSE  # noqa: E402

# TABLE_ROWS = {
#     "T1": ["T1-PRE-COS", "T1-PRE-ARC", "T1-FFT-COS", "T1-FFT-ARC", "T1-LORA-COS", "T1-LORA-ARC",
#            "T1-PETAL-COS", "T1-PETAL-ARC", "T1-REL-COS", "T1-REL-ARC", "T1-PRE-ARC12M", "T1-PETAL-ARC12M"],
#     "T3": ["T1-PRE-COS", "T1-FFT-COS", "T3-ATT", "T3-ATT-MLP-PROJ-FEAT", "T3-ATT-MLP-PROJ-RED-FEAT",
#            "T3-ATT-MLP-FEAT", "T3-ATT-FEAT"],
#     "T4": ["T4-R2", "T4-R4", "T4-R8", "T4-R16", "T4-R32", "T4-R64", "T4-R128"],
#     "T5": ["T1-PRE-COS", "T1-FFT-COS", "T5-BRISQUE", "T5-CNNIQA"],
#     "IMP": ["T1-PETAL-COS", "IMP-P1a-UNIT", "IMP-P1b-SIGMOID", "IMP-P1c-CLIP", "IMP-P2-MEDIAN", "IMP-LR-4e-5",
#             "T1-PETAL-ARC", "IMP-P1b-SIGMOID-ARC"],
#     "OURS": ["T1-REL-ARC", "OURS-REL-ARC", "T1-PETAL-COS", "OURS-PETAL-COS", "T1-PETAL-ARC", "OURS-PETAL-ARC"],
#     "XD": ["T1-PRE-COS", "T1-PRE-COS12M", "T1-REL-COS", "XD-BRIAR-COS4M", "XD-BRIAR-COS12M"],
# }


# def load(runs, rid):
#     real = REUSE.get(rid, rid)
#     p = os.path.join(runs, real, "metrics.json")
#     return json.load(open(p)) if os.path.exists(p) else None


# def row(runs, rid):
#     m = load(runs, rid) or {}
#     ref = P.get(rid) or P.get(REUSE.get(rid, ""), {}) or {}
#     d = {"run": rid, "same_as": REUSE.get(rid, "")}
#     tf = m.get("tinyface", {})
#     for i, k in enumerate(("rank1", "rank5", "rank10")):
#         d[f"TF-{k}"] = tf.get(k)
#         d[f"TF-{k} (paper)"] = ref.get("tf", (None,) * 3)[i] if ref.get("tf") else None
#         if d[f"TF-{k}"] is not None and d[f"TF-{k} (paper)"] is not None:
#             d[f"TF-{k} (Δ)"] = round(d[f"TF-{k}"] - d[f"TF-{k} (paper)"], 2)
#     hq = m.get("hq", {})
#     for i, t in enumerate(HQ_TARGETS):
#         d[t] = hq.get(t)
#         if ref.get("hq"):
#             d[f"{t} (paper)"] = ref["hq"][i]
#     if hq:
#         d["HQ-avg"] = round(sum(hq.values()) / len(hq), 2)
#     d["note"] = R.get(rid, {}).get("note", "")
#     return d


# def seed_table(runs):
#     """Group <RUN> and <RUN>-s<N> folders; report mean ± std (sample std) of every numeric metric."""
#     groups = {}
#     for p in glob.glob(os.path.join(runs, "*", "metrics.json")):
#         name = os.path.basename(os.path.dirname(p))
#         base = re.sub(r"-s\d+$", "", name)
#         if base in R and R[base]["kind"] == "train":
#             groups.setdefault(base, []).append(json.load(open(p)))
#     rows = []
#     for base, ms in sorted(groups.items()):
#         vals = {}
#         for m in ms:
#             for k, v in m.get("tinyface", {}).items():
#                 vals.setdefault(f"TF-{k}", []).append(v)
#             for k, v in m.get("hq", {}).items():
#                 vals.setdefault(k, []).append(v)
#             for k, v in ((m.get("bio") or {}).get("tinyface") or {}).items():
#                 if isinstance(v, (int, float)):
#                     vals.setdefault(f"TF-ver {k}", []).append(v)
#         d = {"run": base, "n_seeds": len(ms), "seeds": ",".join(str(m.get("seed", "")) for m in ms)}
#         for k, v in vals.items():
#             s = pd.Series(v, dtype=float)
#             d[k] = f"{s.mean():.2f} ± {s.std(ddof=1):.2f}" if len(s) > 1 else f"{s.mean():.2f}"
#         rows.append(d)
#     return pd.DataFrame(rows)


# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--runs", required=True)
#     ap.add_argument("--out", default="results_petalface.xlsx")
#     args = ap.parse_args()
#     with pd.ExcelWriter(args.out) as xw:
#         for name, rows in TABLE_ROWS.items():
#             df = pd.DataFrame([row(args.runs, r) for r in rows])
#             df.to_excel(xw, sheet_name=name, index=False)
#             df.to_csv(os.path.splitext(args.out)[0] + f"_{name}.csv", index=False)
#             print(f"\n===== {name} =====")
#             cols = [c for c in df.columns if c.startswith("TF-") or c in ("run", "HQ-avg")]
#             print(df[cols].to_string(index=False))
#         sd = seed_table(args.runs)
#         if len(sd):
#             sd.to_excel(xw, sheet_name="SEEDS", index=False)
#             sd.to_csv(os.path.splitext(args.out)[0] + "_SEEDS.csv", index=False)
#             print("\n===== SEEDS (mean ± std) =====")
#             print(sd.to_string(index=False))
#     print("\nsaved", args.out)


# if __name__ == "__main__":
#     main()

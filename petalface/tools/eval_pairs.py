# """
# Cross-dataset 1:1 verification on a pair list (QMUL-SurvFace, tools/prepare_survface.py), for any run of
# tools/experiments.py (pretrained, fine-tuned, our improvements, BRIAR-fine-tuned checkpoints).

#   python tools/eval_pairs.py --pairs DATA/survface/pairs.csv --runs RUNS --weights WEIGHTS --data_root DATA \
#          --run_names T1-PRE-ARC T1-PETAL-ARC IMP-P1b-SIGMOID XD-BRIAR-COS4M [--tag survface]

# For every run: embeddings of the unique images (tools/infer_lib.py, same pre-processing / flip fusion as the
# TinyFace evaluation, LR images up-sampled to 120 px), cosine score of every pair, then
#   * the SurvFace protocol numbers: TAR@FAR = 0.3 / 0.1 / 0.01 / 0.001 and AUC, plus EER
#   * threshold TRANSFER: FMR / FNMR on SurvFace at the threshold chosen on the TinyFace dev half
#     (<run>/bio_metrics.json) -> how well a threshold calibrated on one LR dataset survives on another
# Writes <runs>/<run>/<tag>_scores.npz, <runs>/<tag>_summary.csv and <runs>/figures/<tag>_roc_det.png.
# A run that has no folder yet (e.g. an eval-only checkpoint never run) is built from the registry.
# """
# import argparse
# import csv
# import json
# import os
# import sys

# import numpy as np

# HERE = os.path.dirname(os.path.abspath(__file__))
# sys.path.insert(0, HERE)
# import bio_metrics as BM  # noqa: E402

# SURV_FARS = (0.3, 0.1, 0.01, 0.001)


# def auc(scores, labels):
#     far, tar, _ = BM.roc(scores, labels)
#     trap = getattr(np, "trapezoid", None) or np.trapz
#     return float(trap(tar, far))


# def read_pairs(path):
#     base = os.path.dirname(os.path.abspath(path))       # paths in pairs.csv are relative to its folder
#     with open(path) as f:
#         r = list(csv.DictReader(f))
#     full = lambda p: p if os.path.isabs(p) else os.path.join(base, p)  # noqa: E731
#     return [full(x["img1"]) for x in r], [full(x["img2"]) for x in r], np.array([int(x["label"]) for x in r], bool)


# def embedder(repo, runs, run, weights, data_root, device=None):
#     from infer_lib import FaceEmbedder
#     d = os.path.join(runs, run)
#     if os.path.exists(os.path.join(d, "config.json")):
#         return FaceEmbedder.from_run(repo, d, weights, data_root, device=device)
#     from experiments import R
#     from run_experiment import load_threshold
#     c = R[run]
#     if c["kind"] != "eval":
#         raise SystemExit(f"{run} is a training run without a folder in {runs}: train / copy it first")
#     thr, _ = load_threshold(data_root, c)
#     return FaceEmbedder(repo, c["network"], os.path.join(weights, c["pre"], "model.pt"), lora_rank=c.get("lora"),
#                         iqa=c.get("iqa"), threshold=thr, device=device, env=c.get("env", {}))


# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--pairs", required=True)
#     ap.add_argument("--runs", required=True)
#     ap.add_argument("--run_names", nargs="+", required=True)
#     ap.add_argument("--weights", required=True)
#     ap.add_argument("--data_root", required=True, help="for iqa_threshold.json")
#     ap.add_argument("--repo", default=os.path.join(HERE, "..", "PETALface"))
#     ap.add_argument("--tag", default="survface")
#     ap.add_argument("--batch_size", type=int, default=256)
#     ap.add_argument("--max_pairs", type=int, default=0, help="debug: use the first N pairs only")
#     args = ap.parse_args()

#     a, b, y = read_pairs(args.pairs)
#     if args.max_pairs:
#         a, b, y = a[:args.max_pairs], b[:args.max_pairs], y[:args.max_pairs]
#     uniq = sorted(set(a) | set(b))
#     pos = {p: i for i, p in enumerate(uniq)}
#     ia, ib = np.array([pos[p] for p in a]), np.array([pos[p] for p in b])
#     print(f"[{args.tag}] {len(y)} pairs ({y.sum()} genuine), {len(uniq)} images")

#     rows, curves = [], {}
#     for run in args.run_names:
#         out_npz = os.path.join(args.runs, run, f"{args.tag}_scores.npz")
#         if os.path.exists(out_npz):
#             z = np.load(out_npz)
#             s, info = z["scores"], {k: z[k] for k in z.files if k not in ("scores", "labels")}
#             print(f"[{run}] reusing {out_npz}")
#         else:
#             fe = embedder(args.repo, args.runs, run, args.weights, args.data_root)
#             E, info = fe.embed(uniq, batch_size=args.batch_size)
#             s = np.sum(E[ia] * E[ib], axis=1)
#             os.makedirs(os.path.dirname(out_npz), exist_ok=True)
#             np.savez(out_npz, scores=s.astype(np.float32), labels=y, **info)
#             del fe
#             try:
#                 import torch
#                 torch.cuda.empty_cache()
#             except Exception:  # noqa: BLE001
#                 pass
#         e, _ = BM.eer(s, y)
#         row = {"run": run, "EER_%": round(100 * e, 2), "AUC_%": round(100 * auc(s, y), 2)}
#         for f in SURV_FARS:
#             t = BM.threshold_at_far(s, y, f)
#             row[f"TAR@FAR={f:g}"] = round(100 * (1 - BM.rates_at(s, y, t)[1]), 2)
#         bj = os.path.join(args.runs, run, "bio_metrics.json")
#         if os.path.exists(bj):
#             v = json.load(open(bj)).get("tinyface", {}).get("verification", {})
#             key = next((k for k in v if k.startswith("thr@devFAR")), None)
#             if key:
#                 fmr, fnmr = BM.rates_at(s, y, v[key])
#                 row[f"TinyFace {key}"] = v[key]
#                 row["FMR_% @TinyFace thr"], row["FNMR_% @TinyFace thr"] = round(100 * fmr, 3), round(100 * fnmr, 2)
#         if "alpha" in info and len(info["alpha"]):
#             al = np.asarray(info["alpha"])
#             row["alpha mean"], row["alpha outside [0,1] %"] = round(float(al.mean()), 3), round(100 * float(((al < 0) | (al > 1)).mean()), 1)
#         rows.append(row)
#         curves[run] = (s, y)
#         print(json.dumps(row))

#     import pandas as pd
#     df = pd.DataFrame(rows)
#     df.to_csv(os.path.join(args.runs, f"{args.tag}_summary.csv"), index=False)
#     print(df.to_string(index=False))
#     import matplotlib
#     matplotlib.use("Agg")
#     import matplotlib.pyplot as plt
#     fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
#     for r, (s, yy) in curves.items():
#         BM.plot_roc(ax[0], s, yy, r)
#         BM.plot_det(ax[1], s, yy, r)
#     ax[0].set_title(f"{args.tag} ROC"); ax[1].set_title(f"{args.tag} DET"); ax[0].legend(fontsize=7)
#     os.makedirs(os.path.join(args.runs, "figures"), exist_ok=True)
#     fig.tight_layout(); fig.savefig(os.path.join(args.runs, "figures", f"{args.tag}_roc_det.png"), dpi=150)
#     print("saved", os.path.join(args.runs, f"{args.tag}_summary.csv"))


# if __name__ == "__main__":
#     main()

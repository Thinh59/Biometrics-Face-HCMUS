# """
# Demo for the video / report (course requirement: enrolment -> verification, one genuine pair, one impostor
# pair, at least one WRONG decision, threshold chosen on a separate set, biometric data blurred).

#   python tools/demo_verify.py --repo PETALface --run_dir RUNS/T1-PETAL-ARC --weights WEIGHTS \
#          --data_root DATA --out RUNS/demo_T1-PETAL-ARC [--compare_run RUNS/T1-PRE-ARC] [--no_live]

# Protocol (TinyFace test set, identities split by label parity like tools/bio_metrics.py)
#   * enrolment  : template of an identity = mean of its Gallery_Match embeddings (L2-normalised)
#   * dev half   : even identities -> threshold at FAR = --far on probe-vs-template scores
#   * demo half  : odd identities  -> genuine accept, impostor reject, false reject / false accept
#   * 1:N        : top-5 of a probe against the whole gallery (match + 153k distractors)
#   * --compare_run: a probe the fine-tuned model gets right and the pretrained model gets wrong (and back)
# Scores are first read from the saved embeddings (tinyface_features.npy, no GPU needed); unless --no_live the
# chosen images are embedded again with the model (tools/infer_lib.py) to show the live pipeline gives the
# same score. Faces in the figure are blurred (--blur 0 to disable for a private check only).
# """
# import argparse
# import json
# import os
# import sys

# import numpy as np

# HERE = os.path.dirname(os.path.abspath(__file__))
# sys.path.insert(0, HERE)
# import bio_metrics as BM  # noqa: E402


# def remap(paths, data_root):
#     """Image paths saved on another machine -> same file under this data_root."""
#     out = []
#     for p in paths:
#         i = p.find("tinyface_aligned_112")
#         out.append(os.path.join(data_root, p[i:]) if i >= 0 else p)
#     return out


# def load_run(run_dir, data_root):
#     F = np.load(os.path.join(run_dir, "tinyface_features.npy")).astype(np.float32)
#     F /= np.linalg.norm(F, axis=1, keepdims=True)
#     paths = open(os.path.join(run_dir, "tinyface_image_paths.txt")).read().split("\n")
#     return F, remap(paths, data_root)


# def templates(F, im, lm):
#     ids = np.unique(lm)
#     T = np.stack([F[im[lm == i]].mean(0) for i in ids])
#     return ids, T / np.linalg.norm(T, axis=1, keepdims=True)


# def blur(img, k):
#     import cv2
#     if k <= 0:
#         return img
#     k = k | 1
#     return cv2.GaussianBlur(img, (k, k), 0)


# def read_rgb(p):
#     import cv2
#     im = cv2.imread(p)
#     return None if im is None else cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--repo", default=os.path.join(HERE, "..", "PETALface"))
#     ap.add_argument("--run_dir", required=True)
#     ap.add_argument("--weights", default="")
#     ap.add_argument("--data_root", required=True)
#     ap.add_argument("--out", required=True)
#     ap.add_argument("--compare_run", default="")
#     ap.add_argument("--far", type=float, default=1e-2, help="operating FAR (templates: fewer impostor scores)")
#     ap.add_argument("--blur", type=int, default=15, help="Gaussian kernel for the figure, 0 = no blur")
#     ap.add_argument("--no_live", action="store_true", help="only use saved embeddings (no model, no GPU)")
#     ap.add_argument("--seed", type=int, default=0)
#     args = ap.parse_args()
#     os.makedirs(args.out, exist_ok=True)
#     rng = np.random.default_rng(args.seed)
#     name = os.path.basename(os.path.normpath(args.run_dir))

#     F, paths = load_run(args.run_dir, args.data_root)
#     ip, lp, im, lm, idist = BM.tinyface_sets(args.data_root, paths)
#     ids, T = templates(F, im, lm)
#     tid = {int(i): k for k, i in enumerate(ids)}

#     # ---------------------------------------------------------------- threshold on the dev half
#     S = F[ip] @ T.T                                       # probe x template
#     Y = lp[:, None] == ids[None, :]
#     pe, te = (lp % 2 == 0), (ids % 2 == 0)
#     dev = pe[:, None] & te[None, :]
#     tst = (~pe)[:, None] & (~te)[None, :]
#     thr = BM.threshold_at_far(S[dev], Y[dev], args.far)
#     fmr, fnmr = BM.rates_at(S[tst], Y[tst], thr)
#     e, _ = BM.eer(S[tst], Y[tst])
#     summary = {"run": name, "far_target_dev": args.far, "threshold": round(thr, 4),
#                "test_FMR_%": round(100 * fmr, 3), "test_FNMR_%": round(100 * fnmr, 2), "test_EER_%": round(100 * e, 2),
#                "n_dev_pairs": int(dev.sum()), "n_test_pairs": int(tst.sum())}
#     print(json.dumps(summary, indent=1))

#     # ---------------------------------------------------------------- pick the demo cases (test half)
#     rows, cols = np.where(tst)
#     s, y = S[rows, cols], Y[rows, cols]
#     cases = []

#     def add(kind, k):
#         p, t = int(ip[rows[k]]), int(ids[cols[k]])
#         cases.append({"case": kind, "probe": paths[p], "probe_id": int(lp[rows[k]]), "claimed_id": t,
#                       "enrol": [paths[int(g)] for g in im[lm == t]][:3], "score": float(s[k]),
#                       "decision": "accept" if s[k] >= thr else "reject", "truth": "genuine" if y[k] else "impostor",
#                       "_p": p, "_t": t})

#     gen_acc = np.where(y & (s >= thr))[0]
#     imp_rej = np.where(~y & (s < thr))[0]
#     fr = np.where(y & (s < thr))[0]
#     fa = np.where(~y & (s >= thr))[0]
#     if len(gen_acc):
#         add("genuine pair -> accept (correct)", gen_acc[np.argsort(s[gen_acc])[len(gen_acc) // 2]])
#     if len(imp_rej):
#         add("impostor pair -> reject (correct)", imp_rej[np.argsort(s[imp_rej])[int(len(imp_rej) * 0.999)]])
#     if len(fr):
#         add("WRONG: genuine rejected (false non-match)", fr[np.argsort(s[fr])[len(fr) // 2]])
#     if len(fa):
#         add("WRONG: impostor accepted (false match)", fa[np.argmax(s[fa])])

#     # ---------------------------------------------------------------- 1:N identification example
#     gal = np.r_[im, idist]
#     lab_g = np.r_[lm, -100 * np.ones(len(idist), int)]
#     odd_probes = np.where(~pe)[0]
#     k = int(rng.choice(odd_probes))
#     sc = F[ip[k]] @ F[gal].T
#     top = np.argsort(-sc)[:5]
#     true_rank = int(1 + (sc[lab_g != lp[k]] > sc[lab_g == lp[k]].max()).sum())
#     ident = {"probe": paths[int(ip[k])], "probe_id": int(lp[k]), "true_rank": true_rank,
#              "top5": [{"image": paths[int(gal[j])], "id": int(lab_g[j]), "score": round(float(sc[j]), 4)} for j in top]}

#     # ---------------------------------------------------------------- fine-tuned vs pretrained
#     if args.compare_run:
#         F2, _ = load_run(args.compare_run, args.data_root)
#         _, T2 = templates(F2, im, lm)
#         S2 = F2[ip] @ T2.T
#         thr2 = BM.threshold_at_far(S2[dev], Y[dev], args.far)
#         s2 = S2[rows, cols]
#         ok1, ok2 = (s >= thr) == y, (s2 >= thr2) == y
#         better = np.where(ok1 & ~ok2 & y)[0]
#         if len(better):
#             add(f"genuine: accepted by {name}, rejected by {os.path.basename(args.compare_run)}",
#                 better[np.argmax(s[better] - s2[better])])
#             cases[-1]["score_compare"], cases[-1]["thr_compare"] = float(s2[better][np.argmax(s[better] - s2[better])]), thr2
#         summary["compare_run"] = os.path.basename(args.compare_run)
#         summary["compare_threshold"] = round(thr2, 4)
#         summary["compare_test_FNMR_%"] = round(100 * BM.rates_at(S2[tst], Y[tst], thr2)[1], 2)

#     # ---------------------------------------------------------------- live re-run with the model
#     if not args.no_live:
#         from infer_lib import FaceEmbedder
#         fe = FaceEmbedder.from_run(args.repo, args.run_dir, args.weights, args.data_root)
#         for c in cases:
#             imgs = [c["probe"]] + [paths[int(g)] for g in im[lm == c["_t"]]]
#             E, info = fe.embed(imgs)
#             t = E[1:].mean(0)
#             c["score_live"] = float(E[0] @ (t / np.linalg.norm(t)))
#             if "alpha" in info:
#                 c["probe_iqa"], c["probe_alpha"] = float(info["iqa"][0]), float(info["alpha"][0])
#             print(f"[live] {c['case']}: saved {c['score']:.4f} | live {c['score_live']:.4f}")

#     # ---------------------------------------------------------------- figure (blurred)
#     import matplotlib
#     matplotlib.use("Agg")
#     import matplotlib.pyplot as plt
#     n = len(cases) + 1
#     fig, axes = plt.subplots(n, 6, figsize=(13, 2.5 * n), squeeze=False)
#     for r, c in enumerate(cases):
#         imgs = [c["probe"]] + c["enrol"]
#         for j in range(6):
#             ax = axes[r, j]; ax.axis("off")
#             if j < len(imgs):
#                 im_ = read_rgb(imgs[j])
#                 if im_ is not None:
#                     ax.imshow(blur(im_, args.blur))
#                 ax.set_title("probe" if j == 0 else f"enrolled #{j}", fontsize=8)
#         txt = (f"{c['case']}\nscore {c['score']:.3f}  thr {thr:.3f}  -> {c['decision'].upper()}  (truth: {c['truth']})")
#         if "score_live" in c:
#             txt += f"\nlive score {c['score_live']:.3f}"
#         if "probe_alpha" in c:
#             txt += f"  CNN-IQA {c['probe_iqa']:.3f}  alpha {c['probe_alpha']:.2f}"
#         if "score_compare" in c:
#             txt += f"\ncompare: score {c['score_compare']:.3f} thr {c['thr_compare']:.3f} -> reject"
#         axes[r, 4].text(0, 0.5, txt, fontsize=8, va="center", color="red" if "WRONG" in c["case"] else "black")
#     r = n - 1
#     for j in range(6):
#         ax = axes[r, j]; ax.axis("off")
#         p = ident["probe"] if j == 0 else ident["top5"][j - 1]["image"]
#         im_ = read_rgb(p)
#         if im_ is not None:
#             ax.imshow(blur(im_, args.blur))
#         ax.set_title("1:N probe" if j == 0 else
#                      f"#{j} id {ident['top5'][j-1]['id'] if ident['top5'][j-1]['id'] >= 0 else 'distractor'}"
#                      f" {ident['top5'][j-1]['score']:.2f}", fontsize=7,
#                      color="green" if j and ident["top5"][j - 1]["id"] == ident["probe_id"] else "black")
#     fig.suptitle(f"{name}: threshold {thr:.3f} chosen on dev identities at FAR={args.far:g} | test FMR "
#                  f"{100*fmr:.2f}% FNMR {100*fnmr:.1f}% | 1:N true rank {true_rank} | faces blurred", fontsize=9)
#     fig.tight_layout()
#     fig.savefig(os.path.join(args.out, "demo_cases.png"), dpi=150)
#     for c in cases:
#         c.pop("_p"); c.pop("_t")
#     json.dump({"summary": summary, "cases": cases, "identification": ident},
#               open(os.path.join(args.out, "demo_cases.json"), "w"), indent=2)
#     print("saved", os.path.join(args.out, "demo_cases.png"), "and demo_cases.json")


# if __name__ == "__main__":
#     main()

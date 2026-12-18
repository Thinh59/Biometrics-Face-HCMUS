# """
# Improvement P3 (cross-paper): post-hoc SCORE NORMALISATION (paper 1, Linghu et al. IJCB'24) applied to
# PETALface embeddings on TinyFace identification -- no re-training.

# Paper 1 normalises scores per *demographic group*; here the "group" is the *image-quality bin* of the
# gallery image (low-res vs. better-res), which is exactly the domain gap PETALface targets.

#   baseline : cosine score (official TinyFace protocol)
#   ZN       : Z-norm per gallery sample (paper-1 M1): s' = (s - mu_g) / sigma_g, cohort = TinyFace train set
#   QN       : quality-bin cohort norm (paper-1 M3 with quality bins instead of demographics):
#              s' = (s - mu_b) / sigma_b, (mu_b, sigma_b) = impostor stats of cohort pairs whose
#              reference falls in quality bin b
# Uses the features dumped by validate_tinyface*.py (tinyface_features.npy, tinyface_image_paths.txt).
# """
# import os
# import sys

# import numpy as np


# def _l2n(x):
#     return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)


# def iqa_scores(paths, metric="cnniqa", batch=256, image_size=120, cache=None):
#     """Quality of each image (same [-1,1] preprocessing as the official code, see petal_ext)."""
#     if cache and os.path.exists(cache):
#         return np.load(cache)
#     import pyiqa
#     import torch
#     from PIL import Image
#     from torchvision import transforms
#     tf = transforms.Compose([transforms.ToTensor(), transforms.Resize((image_size, image_size)),
#                              transforms.Normalize([0.5] * 3, [0.5] * 3)])
#     m = pyiqa.create_metric(metric).cuda()
#     m.check_input_range = False  # [-1,1] input like the official code; new pyiqa asserts [0,1]
#     out = []
#     for i in range(0, len(paths), batch):
#         x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + batch]]).cuda()
#         with torch.no_grad():
#             out.append(m(x).reshape(-1).float().cpu().numpy())
#     q = np.concatenate(out)
#     if cache:
#         np.save(cache, q)
#     return q


# def cohort_stats_per_gallery(gallery, cohort, cohort_labels=None, chunk=8192):
#     """mean / std of scores between every gallery sample and all cohort samples (impostors: different identity
#     is guaranteed because TinyFace train and test identities are disjoint)."""
#     mu = np.empty(len(gallery), np.float32)
#     sd = np.empty(len(gallery), np.float32)
#     for i in range(0, len(gallery), chunk):
#         s = gallery[i:i + chunk] @ cohort.T
#         mu[i:i + chunk] = s.mean(1)
#         sd[i:i + chunk] = s.std(1) + 1e-6
#     return mu, sd


# def quality_bin_stats(cohort, cohort_q, cohort_labels, edges, max_pairs=2_000_000, seed=0):
#     """Impostor score mean/std per quality bin of the *reference* sample (paper-1 M3 with quality groups)."""
#     rng = np.random.default_rng(seed)
#     bins = np.digitize(cohort_q, edges)
#     stats = {}
#     for b in np.unique(bins):
#         ref = np.where(bins == b)[0]
#         n = min(max_pairs, len(ref) * len(cohort))
#         i = rng.integers(0, len(cohort), n)
#         j = rng.choice(ref, n)
#         keep = cohort_labels[i] != cohort_labels[j]
#         s = np.einsum("nd,nd->n", cohort[i[keep]], cohort[j[keep]])
#         stats[int(b)] = (float(s.mean()), float(s.std() + 1e-6))
#     return bins, stats


# def evaluate(tinyface_test, features, score_fn, ranks=(1, 5, 10, 20)):
#     from tinyface_helper import DIR_FAR  # path added in run_all()
#     fp = features[tinyface_test.indices_probe]
#     fg = features[tinyface_test.indices_gallery]
#     score = fp @ fg.T
#     score = score_fn(score)
#     label = tinyface_test.labels_probe[:, None] == tinyface_test.labels_gallery[None, :]
#     res, _, _ = DIR_FAR(score, label, list(ranks))
#     return {f"rank{r}": round(float(v) * 100, 2) for r, v in zip(ranks, res)}


# def run_all(repo, data_root, run_dir, cohort_features, cohort_labels, cohort_q, test_q, n_bins=4):
#     """Return a dict {method: {rank1..}} for baseline / ZN / QN."""
#     sys.path.insert(0, os.path.join(repo, "validation_lq"))
#     import tinyface_helper
#     tt = tinyface_helper.TinyFaceTest(tinyface_root=data_root, alignment_dir_name="tinyface_aligned_112")
#     feats = _l2n(np.load(os.path.join(run_dir, "tinyface_features.npy")).astype(np.float32))
#     saved_paths = open(os.path.join(run_dir, "tinyface_image_paths.txt")).read().split("\n")
#     assert len(saved_paths) == len(feats) and saved_paths[0] == str(tt.image_paths[0]), "path order mismatch"
#     cohort = _l2n(cohort_features.astype(np.float32))
#     gal_idx = tt.indices_gallery
#     out = {"baseline": evaluate(tt, feats, lambda s: s)}

#     mu, sd = cohort_stats_per_gallery(feats[gal_idx], cohort)
#     out["ZN (M1-style)"] = evaluate(tt, feats, lambda s: (s - mu[None, :]) / sd[None, :])

#     edges = np.quantile(cohort_q, np.linspace(0, 1, n_bins + 1)[1:-1])
#     _, st = quality_bin_stats(cohort, cohort_q, cohort_labels, edges)
#     gbins = np.digitize(test_q[gal_idx], edges)
#     gmu = np.array([st.get(int(b), (0.0, 1.0))[0] for b in gbins], np.float32)
#     gsd = np.array([st.get(int(b), (0.0, 1.0))[1] for b in gbins], np.float32)
#     out[f"QN (M3-style, {n_bins} quality bins)"] = evaluate(tt, feats, lambda s: (s - gmu[None, :]) / gsd[None, :])
#     return out

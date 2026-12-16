# """
# Extensions for the PETALface reproduction (copied into the repo root by tools/patch_petalface.py).

# Everything is controlled through environment variables so that the original command lines
# (train_iqa.py / validate_*_iqa.py) stay unchanged. With no variable set, behaviour is
# IDENTICAL to the official code.

#   PETAL_ALPHA_MODE   linear  (default, official: alpha = 0.5 + (q - t), unbounded)
#                      clip    (official formula clipped to [0, 1])
#                      sigmoid (alpha = sigmoid((q - t) / PETAL_ALPHA_TAU))  -> improvement P1
#   PETAL_ALPHA_TAU    temperature of the sigmoid (default 10.0, ~ std of CNN-IQA on TinyFace)
#   PETAL_IQA_INPUT    raw     (default, official: the [-1,1]-normalised tensor is fed to pyiqa)
#                      unit    (tensor mapped back to [0,1], the range pyiqa expects) -> improvement P1
#   PETAL_IQA_ORIENT   raw     (default, official: higher score -> larger alpha, even for BRISQUE)
#                      quality (flip lower-is-better metrics so that larger alpha == better quality)
#   PETAL_ALPHA_LOG    path of a csv file; if set, per-batch alpha / IQA statistics are appended
#   PETAL_LORA_TARGETS comma list of extra LoRA placements for the *static* LoRA model
#                      (network swin_256new): feature, mlp, proj, reduction  -> Table 3 ablation
#   PETAL_IMPL         official (default) | ours: network swin_256new_iqa is built by OUR re-implementation
#                      (ours/petal_ours.py, copied next to this file) instead of backbones/swin_models_iqa.py
#   PETAL_HQ_DUMP      directory; if set, validate_hq*.py saves the cosine score + label of every HQ pair to
#                      <dir>/hq_scores.npz (keys <set>_scores, <set>_labels) -> ROC / DET / EER (tools/bio_metrics.py)
# """
# import os

# import torch
# from torch import nn


# # --------------------------------------------------------------------------- #
# # alpha generation (Eq. in Sec. 3.2 of the paper)
# # --------------------------------------------------------------------------- #

# def _env(name, default):
#     return os.environ.get(name, default).strip().lower()


# def iqa_score(img, iqa):
#     """Return IQA scores of shape (B, 1) following PETAL_IQA_INPUT / PETAL_IQA_ORIENT."""
#     x = img
#     if _env("PETAL_IQA_INPUT", "raw") == "unit":
#         x = (img * 0.5 + 0.5).clamp(0.0, 1.0)
#     with torch.no_grad():
#         score = iqa(x)
#     score = score.reshape(-1, 1).float().to(img.device)
#     if _env("PETAL_IQA_ORIENT", "raw") == "quality" and getattr(iqa, "lower_better", False):
#         score = -score
#     return score


# def generate_alpha(img, iqa, thresh):
#     """Drop-in replacement of generate_alpha() in train_iqa.py / validate_*_iqa.py."""
#     score = iqa_score(img, iqa)
#     thresh = float(thresh)
#     mode = _env("PETAL_ALPHA_MODE", "linear")
#     if mode == "linear":
#         # official: 0.5 if q == t ; 0.5 - (t - q) if q < t ; 0.5 + (q - t) if q > t
#         alpha = 0.5 + (score - thresh)
#     elif mode == "clip":
#         alpha = (0.5 + (score - thresh)).clamp(0.0, 1.0)
#     elif mode == "sigmoid":
#         tau = float(os.environ.get("PETAL_ALPHA_TAU", "10.0"))
#         alpha = torch.sigmoid((score - thresh) / tau)
#     else:
#         raise ValueError(f"Unknown PETAL_ALPHA_MODE={mode}")
#     _log_alpha(score, alpha)
#     return alpha


# def _log_alpha(score, alpha):
#     path = os.environ.get("PETAL_ALPHA_LOG")
#     if not path:
#         return
#     new = not os.path.exists(path)
#     with open(path, "a") as f:
#         if new:
#             f.write("q_mean,q_min,q_max,alpha_mean,alpha_min,alpha_max,frac_alpha_outside_01\n")
#         a = alpha.detach().float()
#         q = score.detach().float()
#         out = ((a < 0) | (a > 1)).float().mean().item()
#         f.write(f"{q.mean().item():.4f},{q.min().item():.4f},{q.max().item():.4f},"
#                 f"{a.mean().item():.4f},{a.min().item():.4f},{a.max().item():.4f},{out:.4f}\n")


# # --------------------------------------------------------------------------- #
# # LoRA placement ablation (Table 3) for the static-LoRA Swin (network swin_256new)
# # --------------------------------------------------------------------------- #

# def _lora_from_linear(lin, r, scale):
#     from backbones.lora_layers import LoRALinear  # repo module
#     new = LoRALinear(lin.in_features, lin.out_features, r=r, scale=scale, bias=lin.bias is not None)
#     # keep parameter names (weight / bias) identical -> pretrained state_dict still loads
#     with torch.no_grad():
#         new.weight.copy_(lin.weight)
#         if lin.bias is not None:
#             new.bias.copy_(lin.bias)
#     return new


# def apply_lora_placement(model, name, r=8, scale=1, use_lora=False):
#     targets = [t.strip() for t in os.environ.get("PETAL_LORA_TARGETS", "").split(",") if t.strip()]
#     if not targets or not use_lora or name != "swin_256new":
#         return model
#     from backbones.lora_layers import LoRALinear
#     n_added = 0
#     for mod_name, module in list(model.named_modules()):
#         for child_name, child in list(module.named_children()):
#             if not isinstance(child, nn.Linear) or isinstance(child, LoRALinear):
#                 continue
#             full = f"{mod_name}.{child_name}" if mod_name else child_name
#             hit = (("mlp" in targets and ".mlp.fc" in f".{full}")
#                    or ("proj" in targets and full.endswith("attn.proj"))
#                    or ("reduction" in targets and full.endswith("downsample.reduction"))
#                    or ("feature" in targets and full.startswith("feature_layer")))
#             if hit:
#                 setattr(module, child_name, _lora_from_linear(child, r, scale))
#                 n_added += 1
#     print(f"[petal_ext] PETAL_LORA_TARGETS={targets}: added LoRA to {n_added} extra Linear layers")
#     return model


# def count_params(model):
#     total = sum(p.numel() for p in model.parameters())
#     lora = sum(p.numel() for n, p in model.named_parameters() if "trainable_lora" in n)
#     return total, lora


# # --------------------------------------------------------------------------- #
# # our own implementation switch (C5) and HQ score dump (C2)
# # --------------------------------------------------------------------------- #

# def build_model(official_get_model, name, kwargs):
#     """Called by the patched backbones.get_model. Returns a model, or None to use the official code."""
#     if _env("PETAL_IMPL", "official") != "ours" or name != "swin_256new_iqa":
#         return None
#     import sys
#     here = os.path.dirname(os.path.abspath(__file__))
#     for cand in (here, os.path.join(here, "..", "ours")):
#         if os.path.exists(os.path.join(cand, "petal_ours.py")) and cand not in sys.path:
#             sys.path.insert(0, cand)
#     import petal_ours
#     kw = dict(kwargs)
#     return petal_ours.build(official_get_model, r=kw.pop("r", 4), scale=kw.pop("scale", 1), **kw)


# def dump_hq(name, embeddings_list, issame):
#     """embeddings_list = [no-flip, flip] embeddings in .bin order (pairs are rows 2k, 2k+1)."""
#     out_dir = os.environ.get("PETAL_HQ_DUMP")
#     if not out_dir:
#         return
#     import numpy as np
#     def _n(e):
#         e = np.asarray(e, dtype=np.float64)
#         return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
#     emb = _n(sum(_n(e) for e in embeddings_list))     # same fusion as the official evaluation
#     scores = np.sum(emb[0::2] * emb[1::2], axis=1).astype(np.float32)
#     labels = np.asarray(issame, dtype=bool)[: len(scores)]
#     os.makedirs(out_dir, exist_ok=True)
#     path = os.path.join(out_dir, "hq_scores.npz")
#     data = dict(np.load(path)) if os.path.exists(path) else {}
#     data[f"{name}_scores"], data[f"{name}_labels"] = scores, labels
#     np.savez(path, **data)
#     print(f"[petal_ext] {name}: {len(scores)} pair scores -> {path}")

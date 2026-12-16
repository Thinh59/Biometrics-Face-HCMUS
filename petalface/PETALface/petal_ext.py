"""
Extensions for the PETALface reproduction (copied into the repo root by tools/patch_petalface.py).

Everything is controlled through environment variables so that the original command lines
(train_iqa.py / validate_*_iqa.py) stay unchanged. With no variable set, behaviour is
IDENTICAL to the official code.

  PETAL_ALPHA_MODE   linear  (default, official: alpha = 0.5 + (q - t), unbounded)
                     clip    (official formula clipped to [0, 1])
                     sigmoid (alpha = sigmoid((q - t) / PETAL_ALPHA_TAU))  -> improvement P1
  PETAL_ALPHA_TAU    temperature of the sigmoid (default 10.0, ~ std of CNN-IQA on TinyFace)
  PETAL_IQA_INPUT    raw     (default, official: the [-1,1]-normalised tensor is fed to pyiqa)
                     unit    (tensor mapped back to [0,1], the range pyiqa expects) -> improvement P1
  PETAL_IQA_ORIENT   raw     (default, official: higher score -> larger alpha, even for BRISQUE)
                     quality (flip lower-is-better metrics so that larger alpha == better quality)
  PETAL_ALPHA_LOG    path of a csv file; if set, per-batch alpha / IQA statistics are appended
  PETAL_LORA_TARGETS comma list of extra LoRA placements for the *static* LoRA model
                     (network swin_256new): feature, mlp, proj, reduction  -> Table 3 ablation
"""
import os

import torch
from torch import nn


# --------------------------------------------------------------------------- #
# alpha generation (Eq. in Sec. 3.2 of the paper)
# --------------------------------------------------------------------------- #

def _env(name, default):
    return os.environ.get(name, default).strip().lower()


def iqa_score(img, iqa):
    """Return IQA scores of shape (B, 1) following PETAL_IQA_INPUT / PETAL_IQA_ORIENT."""
    x = img
    if _env("PETAL_IQA_INPUT", "raw") == "unit":
        x = (img * 0.5 + 0.5).clamp(0.0, 1.0)
    with torch.no_grad():
        score = iqa(x)
    score = score.reshape(-1, 1).float().to(img.device)
    if _env("PETAL_IQA_ORIENT", "raw") == "quality" and getattr(iqa, "lower_better", False):
        score = -score
    return score


def generate_alpha(img, iqa, thresh):
    """Drop-in replacement of generate_alpha() in train_iqa.py / validate_*_iqa.py."""
    score = iqa_score(img, iqa)
    thresh = float(thresh)
    mode = _env("PETAL_ALPHA_MODE", "linear")
    if mode == "linear":
        # official: 0.5 if q == t ; 0.5 - (t - q) if q < t ; 0.5 + (q - t) if q > t
        alpha = 0.5 + (score - thresh)
    elif mode == "clip":
        alpha = (0.5 + (score - thresh)).clamp(0.0, 1.0)
    elif mode == "sigmoid":
        tau = float(os.environ.get("PETAL_ALPHA_TAU", "10.0"))
        alpha = torch.sigmoid((score - thresh) / tau)
    else:
        raise ValueError(f"Unknown PETAL_ALPHA_MODE={mode}")
    _log_alpha(score, alpha)
    return alpha


def _log_alpha(score, alpha):
    path = os.environ.get("PETAL_ALPHA_LOG")
    if not path:
        return
    new = not os.path.exists(path)
    with open(path, "a") as f:
        if new:
            f.write("q_mean,q_min,q_max,alpha_mean,alpha_min,alpha_max,frac_alpha_outside_01\n")
        a = alpha.detach().float()
        q = score.detach().float()
        out = ((a < 0) | (a > 1)).float().mean().item()
        f.write(f"{q.mean().item():.4f},{q.min().item():.4f},{q.max().item():.4f},"
                f"{a.mean().item():.4f},{a.min().item():.4f},{a.max().item():.4f},{out:.4f}\n")


# --------------------------------------------------------------------------- #
# LoRA placement ablation (Table 3) for the static-LoRA Swin (network swin_256new)
# --------------------------------------------------------------------------- #

def _lora_from_linear(lin, r, scale):
    from backbones.lora_layers import LoRALinear  # repo module
    new = LoRALinear(lin.in_features, lin.out_features, r=r, scale=scale, bias=lin.bias is not None)
    # keep parameter names (weight / bias) identical -> pretrained state_dict still loads
    with torch.no_grad():
        new.weight.copy_(lin.weight)
        if lin.bias is not None:
            new.bias.copy_(lin.bias)
    return new


def apply_lora_placement(model, name, r=8, scale=1, use_lora=False):
    targets = [t.strip() for t in os.environ.get("PETAL_LORA_TARGETS", "").split(",") if t.strip()]
    if not targets or not use_lora or name != "swin_256new":
        return model
    from backbones.lora_layers import LoRALinear
    n_added = 0
    for mod_name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if not isinstance(child, nn.Linear) or isinstance(child, LoRALinear):
                continue
            full = f"{mod_name}.{child_name}" if mod_name else child_name
            hit = (("mlp" in targets and ".mlp.fc" in f".{full}")
                   or ("proj" in targets and full.endswith("attn.proj"))
                   or ("reduction" in targets and full.endswith("downsample.reduction"))
                   or ("feature" in targets and full.startswith("feature_layer")))
            if hit:
                setattr(module, child_name, _lora_from_linear(child, r, scale))
                n_added += 1
    print(f"[petal_ext] PETAL_LORA_TARGETS={targets}: added LoRA to {n_added} extra Linear layers")
    return model


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    lora = sum(p.numel() for n, p in model.named_parameters() if "trainable_lora" in n)
    return total, lora

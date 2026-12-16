# """
# Our own re-implementation of the PETALface core (paper Sec. 3.2), written by the group from the paper,
# NOT copied from backbones/lora_layers.py / swin_models_iqa.py.

# What is re-implemented
#   * TwinLoRALinear : W0 x + alpha * B_hq A_hq x + (1 - alpha) * B_lq A_lq x        (paper Eq. for x_out)
#                      W0 frozen, A ~ N(0, 1/r), B = 0 (so the start equals the pretrained model)
#   * LoRALinear      : W0 x + B A x  (single LoRA on the final feature layer, paper "Attention + Feature")
#   * alpha from IQA  : alpha = 0.5 + (q - t), t = mu + sigma over l = 1000 training images (paper, official)
#                       plus the bounded variants we propose (clip, sigmoid)
#   * inject_petal()  : turns the PLAIN pretrained Swin of the repo (network "swin_256new", no LoRA) into
#                       PETALface by replacing every attention qkv Linear with TwinLoRALinear and the feature
#                       Linear with LoRALinear. alpha reaches the attention layers through a per-forward context
#                       instead of changing every forward() signature of the Swin code.

# What is reused from the repo (allowed by the course: "khối mô hình chuẩn"): the Swin-B backbone code and
# its pretrained weights, the training loop (train_iqa.py), losses and data loading.

# Switch it on with environment variable PETAL_IMPL=ours (see tools/petal_ext.py, runs OURS-* in
# tools/experiments.py). ours/test_equivalence.py checks that, with the same weights, our model gives the same
# embeddings as the official PETALface model.
# """
# import torch
# from torch import nn
# from torch.nn import functional as F


# # ------------------------------------------------------------------------------------------------
# # layers
# # ------------------------------------------------------------------------------------------------
# class _LoRABranch(nn.Module):
#     """B @ A with dropout on the output, as described for LoRA (Hu et al.) and used by the paper."""

#     def __init__(self, d_in, d_out, r, dropout=0.1):
#         super().__init__()
#         self.down = nn.Parameter(torch.empty(r, d_in))
#         self.up = nn.Parameter(torch.zeros(d_out, r))
#         nn.init.normal_(self.down, std=1.0 / r)
#         self.drop = nn.Dropout(dropout)

#     def forward(self, x):
#         return self.drop(F.linear(F.linear(x, self.down), self.up))


# class LoRALinear(nn.Linear):
#     """Frozen W0 (+ bias) plus one trainable low-rank update. Parameter names contain 'trainable_lora' so the
#     official training script unfreezes exactly these tensors."""

#     def __init__(self, d_in, d_out, r, scale=1.0, bias=True):
#         super().__init__(d_in, d_out, bias)
#         self.scale = scale
#         self.trainable_lora = _LoRABranch(d_in, d_out, r)

#     def forward(self, x):
#         return F.linear(x, self.weight, self.bias) + self.scale * self.trainable_lora(x)


# class TwinLoRALinear(nn.Linear):
#     """W0 x + alpha * LoRA_hq(x) + (1 - alpha) * LoRA_lq(x).
#     alpha has one value per IMAGE (B, 1); inside Swin, x has B * n_windows rows, so alpha is repeated per
#     window (windows of one image are contiguous after window_partition)."""

#     def __init__(self, d_in, d_out, r, scale=1.0, bias=True):
#         super().__init__(d_in, d_out, bias)
#         self.scale = scale
#         self.trainable_lora_hq = _LoRABranch(d_in, d_out, r)
#         self.trainable_lora_lq = _LoRABranch(d_in, d_out, r)
#         self.ctx = None                       # set by inject_petal(): shared dict holding the current alpha

#     def _alpha_like(self, x):
#         a = self.ctx["alpha"] if self.ctx is not None else None
#         if a is None:
#             raise RuntimeError("TwinLoRALinear: alpha not set (call model(x, alpha))")
#         a = a.reshape(-1).to(x.dtype)
#         rep = x.shape[0] // a.shape[0]
#         if rep * a.shape[0] != x.shape[0]:
#             raise RuntimeError(f"batch {x.shape[0]} is not a multiple of len(alpha)={a.shape[0]}")
#         a = a.repeat_interleave(rep)
#         return a.view(-1, *([1] * (x.dim() - 1)))

#     def forward(self, x):
#         a = self._alpha_like(x)
#         out = F.linear(x, self.weight, self.bias)
#         return out + self.scale * (a * self.trainable_lora_hq(x) + (1 - a) * self.trainable_lora_lq(x))


# # ------------------------------------------------------------------------------------------------
# # alpha from image quality
# # ------------------------------------------------------------------------------------------------
# def alpha_from_quality(q, t, mode="linear", tau=10.0):
#     """q: IQA scores (B,1); t = mu + sigma of the training-set scores.
#     linear  : 0.5 + (q - t)          (paper Sec. 3.2 / official code; NOT bounded to (0, 1))
#     clip    : linear clipped to [0, 1]
#     sigmoid : sigmoid((q - t) / tau)  (our bounded version, tau ~ std of q)"""
#     if mode == "linear":
#         return 0.5 + (q - t)
#     if mode == "clip":
#         return (0.5 + (q - t)).clamp(0, 1)
#     if mode == "sigmoid":
#         return torch.sigmoid((q - t) / tau)
#     raise ValueError(mode)


# def iqa_threshold(scores):
#     """t = mu + sigma over the l sampled training images (population std, as in the paper's formula)."""
#     s = torch.as_tensor(scores, dtype=torch.float64)
#     return float(s.mean() + s.std(unbiased=False))


# # ------------------------------------------------------------------------------------------------
# # turning the plain pretrained Swin into PETALface
# # ------------------------------------------------------------------------------------------------
# def _swap(parent, name, old, new):
#     with torch.no_grad():
#         new.weight.copy_(old.weight)
#         if old.bias is not None:
#             new.bias.copy_(old.bias)
#     setattr(parent, name, new)


# def inject_petal(model, r=8, scale=1.0):
#     """model: repo network 'swin_256new' built WITHOUT LoRA. Returns the same object, modified in place:
#     every '*.attn.qkv' Linear -> TwinLoRALinear, 'feature_layer.2' Linear -> LoRALinear, and
#     model.forward(x, alpha) stores alpha for the twin layers then runs the plain forward."""
#     ctx = {"alpha": None}
#     n_twin = 0
#     for mname, module in list(model.named_modules()):
#         for cname, child in list(module.named_children()):
#             full = f"{mname}.{cname}" if mname else cname
#             if type(child) is nn.Linear and full.endswith("attn.qkv"):
#                 new = TwinLoRALinear(child.in_features, child.out_features, r, scale, child.bias is not None)
#                 new.ctx = ctx
#                 _swap(module, cname, child, new)
#                 n_twin += 1
#             elif type(child) is nn.Linear and full == "feature_layer.2":
#                 _swap(module, cname, child, LoRALinear(child.in_features, child.out_features, r, scale,
#                                                        child.bias is not None))
#     plain_forward = model.forward

#     def forward(x, alpha=None):
#         ctx["alpha"] = alpha if alpha is not None else torch.full((x.shape[0], 1), 0.5, device=x.device)
#         try:
#             return plain_forward(x)
#         finally:
#             ctx["alpha"] = None

#     model.forward = forward                   # instance attribute -> used by nn.Module.__call__ and DDP
#     model._petal_ours = {"twin_layers": n_twin, "rank": r}
#     print(f"[petal_ours] {n_twin} attention qkv -> TwinLoRALinear, feature_layer.2 -> LoRALinear (r={r})")
#     return model


# def build(official_get_model, r=8, scale=1, **kwargs):
#     """Same arguments as backbones.get_model('swin_256new_iqa', ...)."""
#     kwargs = {k: v for k, v in kwargs.items() if k not in ("r", "scale", "use_lora")}
#     model = official_get_model("swin_256new", r=r, scale=scale, use_lora=False, **kwargs)
#     model = inject_petal(model, r=r, scale=scale)
#     plain_load = model.load_state_dict

#     def load_state_dict(sd, strict=True, **kw):  # accepts official (released) and our own checkpoints
#         return plain_load(map_official_state_dict(sd), strict=strict, **kw)

#     model.load_state_dict = load_state_dict
#     return model


# def map_official_state_dict(sd):
#     """Rename an OFFICIAL PETALface state_dict (swin_256new_iqa) to our parameter names.
#     Official LoRALinearTwo: branch 1 gets (1 - alpha) * x  -> our lq ; branch 2 gets alpha * x -> our hq.
#     (alpha multiplies the INPUT there and the OUTPUT here; equal because a LoRA branch is linear.)"""
#     out = {}
#     for k, v in sd.items():
#         k2 = k
#         if ".attn.qkv." in k:
#             k2 = (k.replace("trainable_lora_down2.weight", "trainable_lora_hq.down")
#                    .replace("trainable_lora_up2.weight", "trainable_lora_hq.up")
#                    .replace("trainable_lora_down.weight", "trainable_lora_lq.down")
#                    .replace("trainable_lora_up.weight", "trainable_lora_lq.up"))
#         elif k.startswith("feature_layer.2.trainable_lora"):
#             k2 = (k.replace("trainable_lora_down.weight", "trainable_lora.down")
#                    .replace("trainable_lora_up.weight", "trainable_lora.up"))
#         out[k2] = v
#     return out


# def count(model):
#     total = sum(p.numel() for p in model.parameters())
#     lora = sum(p.numel() for n, p in model.named_parameters() if "trainable_lora" in n)
#     return total, lora


# if __name__ == "__main__":
#     lin = TwinLoRALinear(16, 48, r=4)
#     lin.ctx = {"alpha": torch.tensor([[0.2], [0.9]])}
#     nn.init.normal_(lin.trainable_lora_hq.up)
#     y = lin(torch.randn(2 * 3, 5, 16))
#     print("TwinLoRALinear ok", tuple(y.shape), "params", sum(p.numel() for p in lin.parameters()))

# """
# Check our re-implementation (ours/petal_ours.py) against the official PETALface model.

#   python ours/test_equivalence.py [--repo PETALface] [--ckpt WEIGHTS/swin_arcface_webface4m_tinyface/model.pt]

# 1. Build the official model (swin_256new_iqa, use_lora=True) and give its LoRA tensors random non-zero values
#    (or load the released fine-tuned checkpoint with --ckpt).
# 2. Build ours (plain swin_256new + inject_petal) and load the SAME weights through map_official_state_dict.
# 3. Same images, same alpha (including alpha outside (0,1), as the official formula produces) -> embeddings must
#    match up to float error. Also checks parameter counts and that alpha really changes the output.
# Runs on CPU in about a minute.
# """
# import argparse
# import os
# import sys

# import torch

# HERE = os.path.dirname(os.path.abspath(__file__))


# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--repo", default=os.path.join(HERE, "..", "PETALface"))
#     ap.add_argument("--ckpt", default="")
#     ap.add_argument("--rank", type=int, default=8)
#     args = ap.parse_args()
#     sys.path.insert(0, os.path.abspath(args.repo))
#     sys.path.insert(0, HERE)
#     os.environ.pop("PETAL_IMPL", None)
#     from backbones import get_model
#     import petal_ours as O

#     torch.manual_seed(0)
#     kw = dict(dropout=0.0, fp16=False, num_features=512, r=args.rank, scale=1)
#     off = get_model("swin_256new_iqa", use_lora=True, **kw).eval()
#     if args.ckpt:
#         off.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
#     else:
#         with torch.no_grad():
#             for n, p in off.named_parameters():
#                 if "trainable_lora" in n:
#                     p.normal_(0, 0.02)
#             for m in off.modules():                     # non-trivial BatchNorm statistics
#                 if isinstance(m, torch.nn.BatchNorm1d):
#                     m.running_mean.normal_(0, 0.1); m.running_var.uniform_(0.5, 1.5)
#     ours = O.build(get_model, **kw).eval()
#     missing, unexpected = ours.load_state_dict(O.map_official_state_dict(off.state_dict()), strict=False)
#     assert not missing and not unexpected, (missing[:5], unexpected[:5])

#     x = torch.randn(4, 3, 120, 120)
#     alpha = torch.tensor([[-3.0], [0.2], [0.5], [7.5]])   # official alpha is unbounded
#     with torch.no_grad():
#         a, b = off(x, alpha), ours(x, alpha)
#         c = ours(x, torch.full_like(alpha, 0.5))
#     diff = (a - b).abs().max().item()
#     print(f"max |official - ours| = {diff:.2e}   (scale of output {a.abs().mean():.3f})")
#     print(f"alpha matters: |ours(alpha) - ours(0.5)| = {(b - c).abs().max().item():.3e}")
#     to, lo = O.count(off)
#     tu, lu = O.count(ours)
#     print(f"params official {to/1e6:.2f}M (LoRA {lo/1e3:.0f}k) | ours {tu/1e6:.2f}M (LoRA {lu/1e3:.0f}k)")
#     assert diff < 1e-4 * max(1.0, a.abs().max().item()), "our implementation differs from the official one"
#     assert to == tu and lo == lu
#     print("OK: our re-implementation is numerically equivalent to the official PETALface model")


# if __name__ == "__main__":
#     main()

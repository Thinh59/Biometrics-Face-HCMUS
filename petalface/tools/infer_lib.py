# """
# Small inference library on top of the (patched) official PETALface code, used by the demo (PF04),
# the cross-dataset evaluation on QMUL-SurvFace (PF05) and any ad-hoc analysis.

#   from infer_lib import FaceEmbedder
#   fe = FaceEmbedder.from_run(repo, run_dir, weights, data_root)       # a run folder of run_experiment.py
#   fe = FaceEmbedder(repo, "swin_256new_iqa", ckpt, lora_rank=8, iqa="cnniqa", threshold=t)
#   emb, info = fe.embed(["a.jpg", "b.jpg"])     # (N, 512) L2-normalised, flip-fused like the official eval

# Pre-processing is the one of validation_lq/validate_tinyface*.py: cv2 read -> RGB -> ToTensor -> bicubic
# resize to 120 -> normalise to [-1, 1]; flip test fused with "pre_norm_vector_add" (sum of the raw embeddings
# of the image and its mirror, then L2). alpha comes from petal_ext.generate_alpha (same env switches).
# """
# import json
# import os
# import sys

# import numpy as np
# import torch

# HERE = os.path.dirname(os.path.abspath(__file__))


# def _device(device=None):
#     if device:
#         return device
#     return "cuda" if torch.cuda.is_available() else "cpu"


# def load_state(ckpt, pretrained=None):
#     """Full checkpoint, or lora_only.pt (LoRA + BN buffers) merged onto the pretrained checkpoint."""
#     sd = torch.load(ckpt, map_location="cpu")
#     if not any(k.endswith("patch_embed.proj.weight") for k in sd):     # lora_only.pt of run_experiment.py
#         if not pretrained:
#             raise ValueError(f"{ckpt} only holds LoRA tensors: pass the pretrained model.pt as well")
#         full = torch.load(pretrained, map_location="cpu")
#         full.update(sd)
#         sd = full
#     return sd


# def detect_rank(sd):
#     for k, v in sd.items():
#         if "trainable_lora_down" in k and k.endswith("weight"):
#             return int(v.shape[0])
#         if k.endswith("trainable_lora_lq.down") or k.endswith("trainable_lora.down"):
#             return int(v.shape[0])
#     return None


# class FaceEmbedder:
#     def __init__(self, repo, network, ckpt, lora_rank=None, pretrained=None, iqa=None, threshold=None,
#                  image_size=120, device=None, env=None):
#         repo = os.path.abspath(repo)
#         for p in (repo, HERE):
#             if p not in sys.path:
#                 sys.path.insert(0, p)
#         for k, v in (env or {}).items():
#             os.environ[k] = str(v)
#         from backbones import get_model
#         import petal_ext
#         self.petal_ext = petal_ext
#         self.device = _device(device)
#         sd = load_state(ckpt, pretrained)
#         rank = lora_rank if lora_rank not in (None, "auto") else detect_rank(sd)
#         use_lora = rank is not None
#         self.model = get_model(network, dropout=0.0, fp16=False, num_features=512, r=rank or 8, scale=1,
#                                use_lora=use_lora)
#         self.model.load_state_dict(sd)
#         self.model.eval().to(self.device)
#         self.network, self.rank, self.image_size = network, rank, image_size
#         self.uses_alpha = network.endswith("_iqa")
#         self.threshold = threshold
#         self.iqa = None
#         if self.uses_alpha:
#             import pyiqa
#             self.iqa = pyiqa.create_metric(iqa or "cnniqa", device=torch.device(self.device))
#         from torchvision import transforms
#         from torchvision.transforms import InterpolationMode
#         self.tf = transforms.Compose([
#             transforms.ToTensor(),
#             transforms.Resize(size=(image_size, image_size), interpolation=InterpolationMode.BICUBIC),
#             transforms.Normalize([0.5] * 3, [0.5] * 3)])

#     # ------------------------------------------------------------------------------------------
#     @classmethod
#     def from_run(cls, repo, run_dir, weights, data_root=None, device=None):
#         """Build the model of a run folder written by tools/run_experiment.py."""
#         cfg = json.load(open(os.path.join(run_dir, "config.json")))
#         c = cfg["cfg"]
#         pre = os.path.join(weights, c["pre"], "model.pt")
#         if c["kind"] == "train":
#             ckpt = os.path.join(run_dir, "model.pt")
#             if not os.path.exists(ckpt):
#                 ckpt = os.path.join(run_dir, "lora_only.pt")
#         else:
#             ckpt = pre
#         rank = c.get("lora")
#         return cls(repo, c["network"], ckpt, lora_rank=rank, pretrained=pre, iqa=c.get("iqa"),
#                    threshold=cfg.get("threshold"), device=device, env=c.get("env", {}))

#     # ------------------------------------------------------------------------------------------
#     def load_image(self, x):
#         import cv2
#         from PIL import Image
#         if isinstance(x, str):
#             img = cv2.imread(x)
#             if img is None:
#                 raise FileNotFoundError(x)
#             img = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2RGB)
#         else:                                   # numpy RGB uint8
#             img = np.asarray(x)[:, :, :3]
#         return self.tf(Image.fromarray(img))

#     @torch.no_grad()
#     def _forward(self, x):
#         info = {}
#         if self.uses_alpha:
#             alpha = self.petal_ext.generate_alpha(x, self.iqa, self.threshold)
#             info["alpha"] = alpha.reshape(-1).cpu().numpy()
#             info["iqa"] = self.petal_ext.iqa_score(x, self.iqa).reshape(-1).cpu().numpy()
#             out = self.model(x, alpha)
#         else:
#             out = self.model(x)
#         if isinstance(out, tuple):
#             out = out[0]
#         return out.float(), info

#     @torch.no_grad()
#     def embed(self, images, batch_size=64, flip=True):
#         """images: list of paths or RGB arrays. Returns (N, 512) unit vectors and per-image info
#         (IQA score and alpha of the non-flipped image for PETALface models)."""
#         feats, infos = [], {"alpha": [], "iqa": []}
#         for a in range(0, len(images), batch_size):
#             x = torch.stack([self.load_image(i) for i in images[a:a + batch_size]]).to(self.device)
#             f, info = self._forward(x)
#             if flip:
#                 f2, _ = self._forward(torch.flip(x, dims=[3]))
#                 f = f + f2                       # pre_norm_vector_add
#             feats.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
#             for k in infos:
#                 if k in info:
#                     infos[k].append(info[k])
#         infos = {k: np.concatenate(v) for k, v in infos.items() if v}
#         return np.concatenate(feats), infos


# def cosine(a, b):
#     a = a / np.linalg.norm(a, axis=-1, keepdims=True)
#     b = b / np.linalg.norm(b, axis=-1, keepdims=True)
#     return np.sum(a * b, axis=-1)

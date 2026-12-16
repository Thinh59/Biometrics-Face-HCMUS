# """
# Build the TinyFace folders expected by PETALface from the official TinyFace zip
# (https://qmul-tinyface.github.io/ , Google Drive id 1xTZc7lNmWN33ECO2AKH6FycGdiqIK7W0, 148 MB).

# Output layout (= --data_root of validate_tinyface*.py, --rec of train*.py):
#   <out>/tinyface/Testing_Set/{Probe,Gallery_Match,Gallery_Distractor,*.mat}   (original protocol, copied)
#   <out>/tinyface_aligned_112/{Probe,Gallery_Match,Gallery_Distractor}/*.jpg   (112x112 test images)
#   <out>/tinyface_train_112/<identity>/*.jpg                                    (112x112 training images, ImageFolder)
#   <out>/tinyface_stats.json   ({num_classes, num_image, align_mode, mtcnn_fallback_ratio})

# Alignment:
#   --mode resize  (default) bicubic resize of the native LR face crop to 112x112.
#   --mode mtcnn   5-point MTCNN on a 4x up-sampled crop + similarity transform to the ArcFace template,
#                  falling back to resize when no face is found (AdaFace's README mentions MTCNN).
#   The authors' exact aligned set is only available through AdaFace's Google form; record which mode
#   you used in the report (it is a known deviation).
# """
# import argparse
# import json
# import os
# import shutil

# import cv2
# import numpy as np
# from tqdm import tqdm

# ARCFACE_SRC = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
#                         [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)
# EXTS = (".jpg", ".jpeg", ".png", ".bmp")


# def find_dir(root, name):
#     for dirpath, dirnames, _ in os.walk(root):
#         if name in dirnames:
#             return os.path.join(dirpath, name)
#     return None


# def list_images(root):
#     out = []
#     for dirpath, _, files in os.walk(root):
#         out += [os.path.join(dirpath, f) for f in files if f.lower().endswith(EXTS)]
#     return sorted(out)


# class Aligner:
#     def __init__(self, mode):
#         self.mode = mode
#         self.n_fallback = 0
#         self.n_total = 0
#         if mode == "mtcnn":
#             from facenet_pytorch import MTCNN  # pip install facenet-pytorch
#             import torch
#             self.mtcnn = MTCNN(select_largest=True, post_process=False,
#                                device="cuda" if torch.cuda.is_available() else "cpu", min_face_size=10)

#     def __call__(self, img_bgr):
#         self.n_total += 1
#         if self.mode == "mtcnn":
#             from skimage import transform as trans
#             up = cv2.resize(img_bgr, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
#             rgb = cv2.cvtColor(up, cv2.COLOR_BGR2RGB)
#             try:
#                 boxes, probs, lms = self.mtcnn.detect(rgb, landmarks=True)
#             except Exception:
#                 lms = None
#             if lms is not None and len(lms) > 0:
#                 tform = trans.SimilarityTransform()
#                 tform.estimate(lms[0].astype(np.float32), ARCFACE_SRC)
#                 return cv2.warpAffine(up, tform.params[0:2, :], (112, 112), borderValue=0.0)
#             self.n_fallback += 1
#         return cv2.resize(img_bgr, (112, 112), interpolation=cv2.INTER_CUBIC)


# def identity_of(path, train_root):
#     rel = os.path.relpath(path, train_root)
#     parts = rel.split(os.sep)
#     if len(parts) > 1:  # identity sub-folders
#         return parts[0]
#     return os.path.basename(path).split("_")[0]  # "<id>_<n>.jpg"


# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--src", required=True, help="folder where tinyface.zip was extracted")
#     ap.add_argument("--out", required=True)
#     ap.add_argument("--mode", default="resize", choices=("resize", "mtcnn"))
#     ap.add_argument("--skip_train", action="store_true")
#     ap.add_argument("--skip_test", action="store_true")
#     args = ap.parse_args()

#     test_root = find_dir(args.src, "Testing_Set")
#     train_root = find_dir(args.src, "Training_Set")
#     assert test_root, "Testing_Set not found under --src"
#     print("Testing_Set :", test_root)
#     print("Training_Set:", train_root)
#     os.makedirs(args.out, exist_ok=True)
#     aligner = Aligner(args.mode)

#     # 1) original protocol files (needed by tinyface_helper.TinyFaceTest)
#     dst_test = os.path.join(args.out, "tinyface", "Testing_Set")
#     if not os.path.exists(dst_test):
#         shutil.copytree(test_root, dst_test)

#     # 2) aligned test images
#     if not args.skip_test:
#         for split in ("Probe", "Gallery_Match", "Gallery_Distractor"):
#             src_dir = os.path.join(test_root, split)
#             dst_dir = os.path.join(args.out, "tinyface_aligned_112", split)
#             imgs = list_images(src_dir)
#             for p in tqdm(imgs, desc=f"test/{split}"):
#                 rel = os.path.relpath(p, src_dir)
#                 q = os.path.join(dst_dir, os.path.splitext(rel)[0] + ".jpg")
#                 if os.path.exists(q):
#                     continue
#                 os.makedirs(os.path.dirname(q), exist_ok=True)
#                 img = cv2.imread(p, cv2.IMREAD_COLOR)
#                 cv2.imwrite(q, aligner(img), [cv2.IMWRITE_JPEG_QUALITY, 100])

#     # 3) training images as ImageFolder
#     stats = {}
#     if train_root and not args.skip_train:
#         imgs = list_images(train_root)
#         ids = set()
#         for p in tqdm(imgs, desc="train"):
#             ident = identity_of(p, train_root)
#             ids.add(ident)
#             q = os.path.join(args.out, "tinyface_train_112", ident, os.path.splitext(os.path.basename(p))[0] + ".jpg")
#             if os.path.exists(q):
#                 continue
#             os.makedirs(os.path.dirname(q), exist_ok=True)
#             img = cv2.imread(p, cv2.IMREAD_COLOR)
#             cv2.imwrite(q, aligner(img), [cv2.IMWRITE_JPEG_QUALITY, 100])
#         stats.update(num_classes=len(ids), num_image=len(imgs))
#     stats.update(align_mode=args.mode,
#                  mtcnn_fallback_ratio=(aligner.n_fallback / max(aligner.n_total, 1)) if args.mode == "mtcnn" else None)
#     with open(os.path.join(args.out, "tinyface_stats.json"), "w") as f:
#         json.dump(stats, f, indent=2)
#     print(stats)
#     print("Paper: num_classes=2570, num_image=7804 -> check that the numbers match.")


# if __name__ == "__main__":
#     main()

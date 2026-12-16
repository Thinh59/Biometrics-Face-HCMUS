# """
# QMUL-SurvFace (Cheng, Zhu, Gong, "Surveillance Face Recognition Challenge", arXiv:1804.09691, 2018)
# -> our replacement for the surveillance sets of the paper (BRIAR, IJB-S are not obtainable).
# Site: https://qmul-survface.github.io/   License: research use only, images belong to their owners.
# 463,507 images / 15,573 identities, native surveillance resolution (average ~24x20 px).
# We use its 1:1 VERIFICATION protocol (matched / unmatched pairs of the test identities).

#   python tools/prepare_survface.py --out DATA/survface [--src FOLDER_OR_ARCHIVE] [--download]

# * --download : Google Drive id of the official release (389 MB). Needs internet (Kaggle T4 / molab).
#                On Kaggle without internet: upload the archive once as a private dataset and pass --src.
# * the archive layout has changed between releases, so files are DISCOVERED: every .mat / .txt / .csv
#   whose name contains pos|neg|match|unmatch|pair inside a "verification" folder is read, names are
#   resolved against the images found next to it. If nothing is found the script stops and prints the tree.
# Output: <out>/pairs.csv  (img1, img2 relative to <out>, label 1=genuine 0=impostor) + <out>/summary.json
# Keep <out> as a whole (pairs.csv + raw/ images) when saving it as a PRIVATE Kaggle dataset.
# """
# import argparse
# import csv
# import glob
# import json
# import os
# import shutil
# import tarfile
# import zipfile

# GDRIVE_ID = "13ch6BPaexlKt8gXB_I8aX7p1G3yPm2Bl"
# IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


# def download(dst_dir):
#     import gdown
#     os.makedirs(dst_dir, exist_ok=True)
#     out = os.path.join(dst_dir, "survface_download")
#     try:
#         path = gdown.download(id=GDRIVE_ID, output=out, quiet=False)
#         if path:
#             return path
#     except Exception as e:  # noqa: BLE001
#         print("[survface] not a single file, trying as a folder:", e)
#     gdown.download_folder(id=GDRIVE_ID, output=out, quiet=False)
#     return out


# def extract_all(path, dst):
#     """Extract (recursively) zip / tar archives; returns the folder holding the data."""
#     if os.path.isdir(path):
#         root = path
#     else:
#         root = dst
#         os.makedirs(dst, exist_ok=True)
#         _extract(path, dst)
#     changed = True
#     while changed:                                # nested archives (e.g. Face_Verification_Test_Set.zip)
#         changed = False
#         for a in glob.glob(os.path.join(root, "**", "*"), recursive=True):
#             if os.path.isfile(a) and (zipfile.is_zipfile(a) or a.endswith((".tar", ".tar.gz", ".tgz"))) \
#                     and not os.path.exists(a + ".extracted"):
#                 _extract(a, os.path.dirname(a))
#                 open(a + ".extracted", "w").close()
#                 changed = True
#     return root


# def _extract(a, dst):
#     if zipfile.is_zipfile(a):
#         with zipfile.ZipFile(a) as z:
#             z.extractall(dst)
#     elif tarfile.is_tarfile(a):
#         with tarfile.open(a) as t:
#             t.extractall(dst)
#     elif a.lower().endswith(".rar"):
#         raise SystemExit(f"{a} is a RAR archive: extract it manually (unrar x) and pass the folder with --src")
#     else:
#         raise SystemExit(f"unknown archive type: {a}")


# def _strings(x):
#     """Flatten a MATLAB cell / char array (scipy.io.loadmat) into a list of python strings."""
#     import numpy as np
#     out = []
#     if isinstance(x, str):
#         return [x]
#     if isinstance(x, np.ndarray):
#         if x.dtype.kind in "US":                     # loadmat default chars_as_strings=True
#             return [str(v).strip() for v in x.ravel()]
#         if x.dtype == object:
#             for v in x.ravel():
#                 out += _strings(v)
#             return out
#     return out


# def read_pair_file(path):
#     """Return a list of (name1, name2)."""
#     if path.endswith(".mat"):
#         from scipy.io import loadmat
#         m = {k: v for k, v in loadmat(path).items() if not k.startswith("__")}
#         if not m:
#             raise ValueError(f"empty mat file {path}")
#         arr = max(m.values(), key=lambda v: getattr(v, "size", 0))
#         names = _strings(arr)
#         if arr.ndim == 2 and arr.shape[1] == 2 and len(names) == arr.size:
#             # cell array N x 2 -> ravel is row-major: n1, n2, n1, n2 ...
#             return list(zip(names[0::2], names[1::2]))
#         if arr.ndim == 2 and arr.shape[0] == 2 and len(names) == arr.size:
#             half = len(names) // 2
#             return list(zip(names[:half], names[half:]))
#         raise ValueError(f"cannot read pairs from {path}: array shape {arr.shape}")
#     rows = []
#     with open(path) as f:
#         for line in f:
#             parts = [p for p in line.replace(",", " ").split() if p]
#             if len(parts) >= 2:
#                 rows.append((parts[0], parts[1]))
#     return rows


# def find_pair_files(root):
#     cands = []
#     for p in glob.glob(os.path.join(root, "**", "*"), recursive=True):
#         n = os.path.basename(p).lower()
#         if os.path.isfile(p) and n.endswith((".mat", ".txt", ".csv")) and "verif" in p.lower() \
#                 and any(t in n for t in ("pos", "neg", "match", "pair")):
#             cands.append(p)
#     pos = [p for p in cands if any(t in os.path.basename(p).lower() for t in ("pos", "positive"))
#            or ("match" in os.path.basename(p).lower() and "unmatch" not in os.path.basename(p).lower()
#                and "mismatch" not in os.path.basename(p).lower())]
#     neg = [p for p in cands if any(t in os.path.basename(p).lower() for t in ("neg", "unmatch", "mismatch"))]
#     return pos, neg


# def tree(root, depth=3):
#     lines = []
#     for d, ds, fs in os.walk(root):
#         lvl = d[len(root):].count(os.sep)
#         if lvl > depth:
#             continue
#         lines.append("  " * lvl + os.path.basename(d) + f"/  ({len(fs)} files)")
#         lines += ["  " * (lvl + 1) + f for f in sorted(fs)[:5] if not f.lower().endswith(IMG_EXT)]
#     return "\n".join(lines[:80])


# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--out", required=True)
#     ap.add_argument("--src", default="", help="archive or extracted folder (Kaggle dataset)")
#     ap.add_argument("--download", action="store_true")
#     args = ap.parse_args()
#     os.makedirs(args.out, exist_ok=True)
#     if args.download and not args.src:
#         args.src = download(os.path.join(args.out, "_download"))
#     if not args.src:
#         raise SystemExit("give --src (archive / folder) or --download")
#     src = args.src
#     if not os.path.isdir(src) or not os.access(src, os.W_OK):     # /kaggle/input is read-only
#         if os.path.isdir(src):
#             dst = os.path.join(args.out, "raw")
#             if not os.path.exists(dst):
#                 shutil.copytree(src, dst)
#             src = dst
#         else:
#             src = extract_all(src, os.path.join(args.out, "raw"))
#     root = extract_all(src, src)

#     pos_files, neg_files = find_pair_files(root)
#     if not pos_files or not neg_files:
#         raise SystemExit("could not find the verification pair lists. Tree:\n" + tree(root))
#     print("[survface] positive pair files:", pos_files)
#     print("[survface] negative pair files:", neg_files)

#     # resolve names -> image paths (search the verification folder first)
#     vroot = os.path.dirname(pos_files[0])
#     imgs = {}
#     for base in (vroot, root):
#         for p in glob.glob(os.path.join(base, "**", "*"), recursive=True):
#             if p.lower().endswith(IMG_EXT):
#                 imgs.setdefault(os.path.basename(p), p)
#         if imgs:
#             break
#     rows, missing = [], 0
#     for files, lab in ((pos_files, 1), (neg_files, 0)):
#         for f in files:
#             for a, b in read_pair_file(f):
#                 pa, pb = imgs.get(os.path.basename(a.strip())), imgs.get(os.path.basename(b.strip()))
#                 if pa and pb:
#                     rows.append((pa, pb, lab))
#                 else:
#                     missing += 1
#     if not rows:
#         raise SystemExit(f"no pair could be resolved to an image ({missing} missing). Tree:\n" + tree(root))
#     with open(os.path.join(args.out, "pairs.csv"), "w", newline="") as f:
#         w = csv.writer(f)
#         w.writerow(["img1", "img2", "label"])
#         base = os.path.abspath(args.out)                # relative paths: the folder can become a Kaggle dataset
#         w.writerows([(os.path.relpath(a, base), os.path.relpath(b, base), lab) for a, b, lab in rows])
#     n_pos = sum(r[2] for r in rows)
#     summ = {"n_pairs": len(rows), "n_genuine": n_pos, "n_impostor": len(rows) - n_pos, "unresolved": missing,
#             "n_images": len({r[0] for r in rows} | {r[1] for r in rows}), "pair_files": pos_files + neg_files,
#             "source": "QMUL-SurvFace, https://qmul-survface.github.io/ (research use only)"}
#     json.dump(summ, open(os.path.join(args.out, "summary.json"), "w"), indent=2)
#     print(json.dumps(summ, indent=2))


# if __name__ == "__main__":
#     main()

# """
# Download everything PETALface Protocol-1 needs (all public, no request form):
#   * TinyFace zip (official Google Drive, 148 MB)
#   * 6 high-quality verification .bin files (Google Drive links from the PETALface README)
#   * Swin-B checkpoints from https://huggingface.co/kartiknarayan/PETALface (855 MB each)

#   python tools/download_assets.py --data_root /kaggle/working/data --weights /kaggle/working/weights \
#          --models swin_cosface_webface4m swin_arcface_webface4m
# """
# import argparse
# import glob
# import os
# import shutil
# import sys
# import zipfile

# TINYFACE_ID = "1xTZc7lNmWN33ECO2AKH6FycGdiqIK7W0"
# HQ_IDS = {  # PETALface README, "Download Data"
#     "lfw": "1iGYoCyhpq-Pi9Trpe7wrDs_J88Prz8ck",
#     "cfp_fp": "1lhDVa0QG3yWkWOgPIUZePQRsxvf274YG",
#     "cplfw": "1MSA_grs6JAlyNQ3v7Dulc1URfupQZiJ3",
#     "agedb_30": "1HwIyBR429B7aOsghST59Styr3K90O2Ek",
#     "calfw": "1_xAoOaAjVXhaG5JfzzXnZyQHrB81X0zS",
#     "cfp_ff": "1HnQf1sfzxEhk2QItsXAXsgV3TXBbElIS",
# }
# ALL_MODELS = ["swin_cosface_webface4m", "swin_arcface_webface4m", "swin_arcface_webface12m",
#               "swin_cosface_webface12m", "swin_arcface_webface4m_tinyface", "swin_cosface_webface4m_tinyface",
#               "swin_cosface_webface4m_briar", "swin_cosface_webface12m_briar"]


# def gdown_file(file_id, dst):
#     import gdown
#     if os.path.exists(dst) and os.path.getsize(dst) > 0:
#         return dst
#     os.makedirs(os.path.dirname(dst), exist_ok=True)
#     gdown.download(id=file_id, output=dst, quiet=False)
#     return dst


# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--data_root", required=True)
#     ap.add_argument("--weights", required=True)
#     ap.add_argument("--models", nargs="*", default=ALL_MODELS[:2])
#     ap.add_argument("--skip_tinyface", action="store_true")
#     ap.add_argument("--skip_hq", action="store_true")
#     args = ap.parse_args()

#     if not args.skip_tinyface:
#         z = gdown_file(TINYFACE_ID, os.path.join(args.data_root, "_download", "tinyface.zip"))
#         raw = os.path.join(args.data_root, "_raw_tinyface")
#         if not os.path.exists(raw):
#             with zipfile.ZipFile(z) as f:
#                 f.extractall(raw)
#         print("TinyFace extracted to", raw)

#     if not args.skip_hq:
#         hq = os.path.join(args.data_root, "HQ_val")
#         os.makedirs(hq, exist_ok=True)
#         for name, fid in HQ_IDS.items():
#             dst = os.path.join(hq, f"{name}.bin")
#             if os.path.exists(dst):
#                 continue
#             tmp = gdown_file(fid, os.path.join(args.data_root, "_download", f"{name}.download"))
#             if zipfile.is_zipfile(tmp):  # some links may be zipped
#                 with zipfile.ZipFile(tmp) as f:
#                     f.extractall(os.path.join(args.data_root, "_download", name))
#                 cand = glob.glob(os.path.join(args.data_root, "_download", name, "**", "*.bin"), recursive=True)
#                 shutil.copy(cand[0], dst)
#             else:
#                 shutil.copy(tmp, dst)
#         print("HQ bins:", sorted(os.listdir(hq)))

#     # attached Kaggle dataset (offline bundle / petalface-weights) first, Hugging Face otherwise
#     sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
#     from env_setup import get_weights
#     get_weights(args.models, args.weights)
#     for m in args.models:
#         print("weights:", os.path.join(args.weights, m, "model.pt"))


# if __name__ == "__main__":
#     main()

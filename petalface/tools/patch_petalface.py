"""
Patch the official PETALface repo so that it runs on Kaggle / Colab (Python 3.10-3.11, numpy>=1.24,
no mxnet, 1-2 GPUs) WITHOUT changing the method. Idempotent: safe to run several times.

Usage:  python tools/patch_petalface.py --repo PETALface

What is changed (all listed in the reproduction report):
  P0  copy tools/mx_compat.py + tools/petal_ext.py into the repo root
  P1  `import mxnet as mx` -> try mxnet, fall back to mx_compat           (env / install fix)
  P2  np.object / np.bool / np.int / np.float -> builtins                 (numpy>=1.24 fix)
  P3  ImageFolder branch of dataset.py: add Resize(image_size)            (TinyFace train set is an image folder)
  P4  train.py / train_iqa.py: load --load_pretrained also WITHOUT --use_lora  (needed for the Full-FT baseline;
      the official script silently trains from scratch otherwise)
  P5  generate_alpha() -> petal_ext.generate_alpha() (identical by default, adds improvement switches)
  P6  TinyFace evaluation: ranks [1,5,10,20] (paper reports Rank-10), save features, csv with all ranks,
      num_workers from env
  P7  backbones.get_model -> optional extra LoRA placements (Table 3 ablation)
  P8  optional imports (brisque package is not needed: pyiqa provides BRISQUE)
"""
import argparse
import os
import re
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
MARK = "# [patched-for-kaggle]"


def read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


def write(p, s):
    with open(p, "w", encoding="utf-8") as f:
        f.write(s)


def sub_once(path, old, new, count=1, required=True):
    s = read(path)
    if new in s:
        return False
    if old not in s:
        if required:
            raise RuntimeError(f"pattern not found in {path}:\n{old}")
        return False
    write(path, s.replace(old, new, count))
    return True


MX_IMPORT = (
    "try:\n"
    "    import mxnet as mx  " + MARK + "\n"
    "except Exception:\n"
    "    import sys as _s, os as _o\n"
    "    _s.path.insert(0, _o.path.abspath(_o.path.join(_o.path.dirname(__file__), '..')))\n"
    "    _s.path.insert(0, _o.path.abspath(_o.path.dirname(__file__)))\n"
    "    import mx_compat as mx\n"
)


def patch_mxnet(repo):
    n = 0
    for root, _, files in os.walk(repo):
        for fn in files:
            if not fn.endswith(".py") or fn in ("mx_compat.py", "petal_ext.py"):
                continue
            p = os.path.join(root, fn)
            s = read(p)
            if "import mxnet as mx" not in s or MARK in s:
                continue
            s = s.replace("import mxnet as mx\n", MX_IMPORT, 1)
            s = s.replace("from mxnet import ndarray as nd\n", "nd = mx.nd\n")
            write(p, s)
            n += 1
    print(f"[P1] mxnet fallback added to {n} files")


def patch_numpy(repo):
    pat = re.compile(r"np\.(object|bool|int|float)\b(?![_\d(])")
    n = 0
    for root, _, files in os.walk(repo):
        for fn in files:
            if fn.endswith(".py"):
                p = os.path.join(root, fn)
                s = read(p)
                s2 = pat.sub(lambda m: m.group(1), s)
                if s2 != s:
                    write(p, s2)
                    n += 1
    print(f"[P2] numpy aliases fixed in {n} files")


def patch_dataset(repo):
    p = os.path.join(repo, "dataset", "dataset.py")
    ok = sub_once(
        p,
        "             transforms.RandomHorizontalFlip(),\n             transforms.ToTensor(),",
        "             transforms.RandomHorizontalFlip(),\n"
        "             transforms.Resize((image_size, image_size)),  " + MARK + "\n"
        "             transforms.ToTensor(),",
    )
    print(f"[P3] ImageFolder resize: {'patched' if ok else 'already'}")


FULLFT_LOAD = (
    "    elif args.load_pretrained:  " + MARK + " Full-FT baseline: start from the pretrained model\n"
    "        _ckpt = torch.load(os.path.join(args.load_pretrained, 'model.pt'), map_location='cpu')\n"
    "        _missing = backbone.module.load_state_dict(_ckpt, strict=False)\n"
    "        logging.info(f'Loaded pretrained (no LoRA). missing={len(_missing.missing_keys)} unexpected={len(_missing.unexpected_keys)}')\n"
    "        del _ckpt\n"
)


def patch_train(repo):
    for fn in ("train.py", "train_iqa.py"):
        p = os.path.join(repo, fn)
        s = read(p)
        if MARK not in s:
            anchor = "            if 'trainable_lora' in name:\n                p.requires_grad = True\n"
            assert anchor in s, f"anchor missing in {fn}"
            s = s.replace(anchor, anchor + FULLFT_LOAD, 1)
            # optional brisque import (pyiqa is what is actually used)
            s = s.replace("from brisque import BRISQUE\n",
                          "try:\n    from brisque import BRISQUE\nexcept Exception:\n    BRISQUE = None\n")
            s = s.replace("from skimage import img_as_float32\n",
                          "try:\n    from skimage import img_as_float32\nexcept Exception:\n    pass\n")
            if fn == "train_iqa.py":
                s = s.replace("import pyiqa\n", "import pyiqa\nimport petal_ext\n", 1)
                s = s.replace("alpha = generate_alpha(img.clone(), iqa, threshold)",
                              "alpha = petal_ext.generate_alpha(img.clone(), iqa, threshold)")
            write(p, s)
            print(f"[P4/P5] patched {fn}")
        else:
            print(f"[P4/P5] {fn} already patched")


def patch_validation(repo):
    files = [
        os.path.join(repo, "validation_hq", "validate_hq_iqa.py"),
        os.path.join(repo, "validation_lq", "validate_tinyface_iqa.py"),
        os.path.join(repo, "validation_ijb", "eval_ijb_iqa.py"),
        os.path.join(repo, "validation_lq", "validate_ijbs_iqa.py"),
    ]
    for p in files:
        if not os.path.exists(p):
            continue
        s = read(p)
        if "petal_ext" in s:
            continue
        s = s.replace("import pyiqa\n",
                      "import pyiqa\nimport sys as _sys, os as _os\n"
                      "_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))\n"
                      "import petal_ext  " + MARK + "\n", 1)
        s = re.sub(r"(?<![\w.])generate_alpha\((?!img, iqa, thresh\))", "petal_ext.generate_alpha(", s)
        s = s.replace("from skimage import img_as_float32\n",
                      "try:\n    from skimage import img_as_float32\nexcept Exception:\n    pass\n")
        write(p, s)
        print(f"[P5] alpha hook in {os.path.relpath(p, repo)}")

    # TinyFace: Rank-10, save features, workers
    for fn in ("validate_tinyface.py", "validate_tinyface_iqa.py"):
        p = os.path.join(repo, "validation_lq", fn)
        s = read(p)
        if "ranks=[1,5,10,20]" in s:
            continue
        s = s.replace("results = tinyface_test.test_identification(features, ranks=[1,5,20])",
                      "results = tinyface_test.test_identification(features, ranks=[1,5,10,20])  " + MARK + "\n"
                      "    np.save(os.path.join(save_path, 'tinyface_features.npy'), features)\n"
                      "    np.save(os.path.join(save_path, 'tinyface_norms.npy'), norms)\n"
                      "    with open(os.path.join(save_path, 'tinyface_image_paths.txt'), 'w') as _f:\n"
                      "        _f.write('\\n'.join(map(str, img_paths)))")
        s = s.replace("pd.DataFrame({'rank':[1,5,20], 'values':results})",
                      "pd.DataFrame({'rank':[1,5,10,20], 'values':results})")
        s = s.replace("num_workers=8,", "num_workers=int(os.environ.get('NUM_WORKERS', 4)),")
        write(p, s)
        print(f"[P6] {fn}: rank-10 + feature dump")


GET_MODEL_WRAP = '''

# ''' + MARK + ''' optional extra LoRA placements (Table 3 ablation), no-op unless PETAL_LORA_TARGETS is set
_official_get_model = get_model


def get_model(name, **kwargs):
    _r, _scale, _use = kwargs.get("r", 4), kwargs.get("scale", 1), kwargs.get("use_lora", False)
    model = _official_get_model(name, **kwargs)
    try:
        import petal_ext
        model = petal_ext.apply_lora_placement(model, name, r=_r, scale=_scale, use_lora=_use)
    except ImportError:
        pass
    return model
'''


def patch_get_model(repo):
    p = os.path.join(repo, "backbones", "__init__.py")
    s = read(p)
    if MARK in s:
        print("[P7] get_model already wrapped")
        return
    write(p, s + GET_MODEL_WRAP)
    print("[P7] get_model wrapped")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.path.join(HERE, "..", "PETALface"))
    args = ap.parse_args()
    repo = os.path.abspath(args.repo)
    for f in ("mx_compat.py", "petal_ext.py"):
        shutil.copy(os.path.join(HERE, f), os.path.join(repo, f))
    print("[P0] copied mx_compat.py, petal_ext.py")
    patch_mxnet(repo)
    patch_numpy(repo)
    patch_dataset(repo)
    patch_train(repo)
    patch_validation(repo)
    patch_get_model(repo)
    print("done.")


if __name__ == "__main__":
    main()

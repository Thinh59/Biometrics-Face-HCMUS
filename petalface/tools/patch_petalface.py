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
  P9  validate_hq*.py: save every pair score (env PETAL_HQ_DUMP) -> ROC / DET / EER of the HQ sets
  P7 also routes swin_256new_iqa to our own re-implementation when PETAL_IMPL=ours (ours/petal_ours.py)
  P10 new PyTorch (>=2.7 removed LRScheduler(verbose=...); >=2.6 torch.load defaults to weights_only=True):
      drop the verbose argument in lr_scheduler.py, load our own training checkpoints with weights_only=False
  P11 new scipy (interp1d 'slinear' refuses repeated x): VAL@FAR interpolation uses the unique FAR values
      (first threshold of each); this only affects VAL@FAR=1e-3, never the reported accuracy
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
    # keep the file's own line endings (several official files use CRLF) -> minimal diffs
    if os.path.exists(p):
        with open(p, "rb") as f:
            if b"\r\n" in f.read():
                s = s.replace("\r\n", "\n").replace("\n", "\r\n")
    with open(p, "w", encoding="utf-8", newline="") as f:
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


GET_MODEL_WRAP_V1 = """
    model = _official_get_model(name, **kwargs)
    try:
        import petal_ext
        model = petal_ext.apply_lora_placement(model, name, r=_r, scale=_scale, use_lora=_use)
    except ImportError:
        pass
    return model
"""

GET_MODEL_BODY_V2 = """
    try:
        import petal_ext
    except ImportError:
        return _official_get_model(name, **kwargs)
    model = petal_ext.build_model(_official_get_model, name, kwargs) if hasattr(petal_ext, "build_model") else None
    if model is None:  """ + MARK + """ v2: PETAL_IMPL=ours
        model = _official_get_model(name, **kwargs)
    return petal_ext.apply_lora_placement(model, name, r=_r, scale=_scale, use_lora=_use)
"""

GET_MODEL_WRAP = '''

# ''' + MARK + ''' extra LoRA placements (Table 3) and PETAL_IMPL=ours; no-op unless those env variables are set
_official_get_model = get_model


def get_model(name, **kwargs):
    _r, _scale, _use = kwargs.get("r", 4), kwargs.get("scale", 1), kwargs.get("use_lora", False)''' + GET_MODEL_BODY_V2


def patch_get_model(repo):
    p = os.path.join(repo, "backbones", "__init__.py")
    s = read(p)
    if "v2: PETAL_IMPL=ours" in s:
        print("[P7] get_model already wrapped (v2)")
        return
    if MARK in s:
        assert GET_MODEL_WRAP_V1 in s, "unexpected get_model wrapper"
        write(p, s.replace(GET_MODEL_WRAP_V1, GET_MODEL_BODY_V2))
        print("[P7] get_model wrapper upgraded to v2")
        return
    write(p, s + GET_MODEL_WRAP)
    print("[P7] get_model wrapped")


HQ_IMPORT = ("import sys as _sys, os as _os\n"
             "_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))\n"
             "import petal_ext  " + MARK + "\n")


def patch_hq_dump(repo):
    for fn in ("validate_hq.py", "validate_hq_iqa.py"):
        p = os.path.join(repo, "validation_hq", fn)
        s = read(p)
        if "petal_ext.dump_hq" in s:
            continue
        if "import petal_ext" not in s:
            s = s.replace("from backbones import get_model\n", HQ_IMPORT + "from backbones import get_model\n", 1)
        anchor = "            log_root.info(f'[{self.ver_name_list[i]}] Accuracy: {acc2:.5f}±{std2:.5f}')\n"
        assert anchor in s, f"anchor missing in {fn}"
        s = s.replace(anchor, anchor + "            petal_ext.dump_hq(self.ver_name_list[i], embeddings_list, self.issame_list[i])  "
                      + MARK + "\n", 1)
        write(p, s)
        print(f"[P9] HQ pair-score dump in {fn}")


def patch_torch_compat(repo):
    """P10: the official code was written for an older PyTorch; the method is unchanged."""
    p = os.path.join(repo, "lr_scheduler.py")
    if sub_once(p, "super().__init__(optimizer, last_epoch=last_epoch, verbose=verbose)",
                "super().__init__(optimizer, last_epoch=last_epoch)  " + MARK):
        print("[P10] lr_scheduler.py: dropped verbose")
    for fn in ("train.py", "train_iqa.py"):
        p = os.path.join(repo, fn)
        s = read(p)
        n = 0
        for old in ('torch.load(weights_path)',
                    'torch.load(os.path.join(args.output, f"checkpoint_gpu_{rank}.pt"))'):
            if old in s:
                s = s.replace(old, old[:-1] + ", weights_only=False)")
                n += 1
        if n:
            write(p, s)
            print(f"[P10] {fn}: weights_only=False for {n} checkpoint load(s)")


def patch_scipy_compat(repo):
    """P11: HQ verification crashed with 'Expect x to not have duplicates' (new scipy)."""
    old = "f = interpolate.interp1d(far_train, thresholds, kind='slinear')"
    new = ("_far, _idx = np.unique(far_train, return_index=True)  " + MARK + "\n"
           "            f = interpolate.interp1d(_far, thresholds[_idx], kind='slinear')")
    for fn in ("validation_hq/validate_hq.py", "validation_hq/validate_hq_iqa.py", "utils/evaluate_utils.py"):
        if sub_once(os.path.join(repo, fn), old, new, required=False):
            print(f"[P11] {fn}: unique FAR values before interp1d")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.path.join(HERE, "..", "PETALface"))
    args = ap.parse_args()
    repo = os.path.abspath(args.repo)
    for f in ("mx_compat.py", "petal_ext.py"):
        shutil.copy(os.path.join(HERE, f), os.path.join(repo, f))
    shutil.copy(os.path.join(HERE, "..", "ours", "petal_ours.py"), os.path.join(repo, "petal_ours.py"))
    print("[P0] copied mx_compat.py, petal_ext.py, petal_ours.py")
    patch_mxnet(repo)
    patch_numpy(repo)
    patch_dataset(repo)
    patch_train(repo)
    patch_validation(repo)
    patch_get_model(repo)
    patch_hq_dump(repo)
    patch_torch_compat(repo)
    patch_scipy_compat(repo)
    print("done.")


if __name__ == "__main__":
    main()

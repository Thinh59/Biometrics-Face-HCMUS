"""
Run one PETALface experiment end-to-end (train -> TinyFace eval -> HQ eval -> metrics.json).

  python tools/run_experiment.py --run T1-PETAL-ARC \
      --repo PETALface --data_root /kaggle/working/data --weights /kaggle/working/weights \
      --out /kaggle/working/runs

* resumable: if <out>/<run>/checkpoint_gpu_0.pt exists, training restarts with --resume
  (keep the SAME number of GPUs between sessions, the checkpoint is per rank)
* effective batch = 64 as in the paper (8 GPUs x 8). Default: batch_per_gpu * n_gpu * grad_acc = 64
* --stage train / eval / all, --dry_run prints the commands only
* --seed N   repeat a training run with another seed -> folder <RUN>-s<N> (the default seed 19 keeps <RUN>)
* after evaluation: HQ pair scores (hq_scores.npz) + bio_metrics.json (EER, TAR@FAR, threshold chosen on a
  separate dev half, CMC) are written next to metrics.json (tools/bio_metrics.py)
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiments import HQ_TARGETS, MARGINS, P, R  # noqa: E402


def n_gpus():
    try:
        import torch
        return max(torch.cuda.device_count(), 1)
    except Exception:
        return 1


def load_threshold(data_root, cfg):
    if not cfg.get("iqa"):
        return None, None
    path = os.path.join(data_root, "iqa_threshold.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing: run tools/compute_iqa_threshold.py first (notebook PF00)")
    st = json.load(open(path))[cfg["iqa"]][cfg.get("iqa_input", "raw")]
    t = st["median"] if cfg.get("thr") == "median" else st["t"]
    return t, st["sigma"]


def run(cmd, env, log_path, dry, cwd=None):
    print("\n$ " + " ".join(cmd) + "\n", flush=True)
    if dry:
        return 0, ""
    with open(log_path, "a", encoding="utf-8") as log:
        p = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        out = []
        for line in p.stdout:
            sys.stdout.write(line)
            log.write(line)
            out.append(line)
        p.wait()
    return p.returncode, "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--repo", default="PETALface")
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", default="all", choices=("all", "train", "eval"))
    ap.add_argument("--ngpu", type=int, default=0)
    ap.add_argument("--total_batch", type=int, default=64)
    ap.add_argument("--batch_per_gpu", type=int, default=0, help="0 = auto (32 LoRA, 16 full-FT)")
    ap.add_argument("--epochs", type=int, default=0, help="override (e.g. 1 for a smoke test)")
    ap.add_argument("--eval_batch", type=int, default=128)
    ap.add_argument("--skip_hq", action="store_true")
    ap.add_argument("--cleanup", action="store_true", help="delete checkpoint_gpu_*.pt / model.pt after eval")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--seed", type=int, default=None, help="override the training seed (C1, >= 3 seeds)")
    ap.add_argument("--far", type=float, default=1e-3, help="operating point FAR for the decision threshold")
    args = ap.parse_args()

    # refuse the old unaligned TinyFace (petalface-data v1, align_mode "resize"): Rank-1 ~40 instead of ~75
    stats_path = os.path.join(args.data_root, "tinyface_stats.json")
    if os.path.exists(stats_path) and json.load(open(stats_path)).get("align_mode", "resize") == "resize":
        sys.exit(f"{args.data_root} holds the unaligned TinyFace (align_mode resize): attach petalface-data-adaface (PF00b)")

    cfg = dict(R[args.run])
    run_name = args.run
    if args.seed is not None and args.seed != cfg.get("seed"):
        if cfg["kind"] != "train":
            sys.exit("--seed only makes sense for training runs")
        cfg["seed"] = args.seed
        run_name = f"{args.run}-s{args.seed}"
    repo = os.path.abspath(args.repo)
    out_dir = os.path.join(os.path.abspath(args.out), run_name)
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "run.log")
    ngpu = args.ngpu or n_gpus()
    thr, sigma = load_threshold(args.data_root, cfg)

    env = os.environ.copy()
    env.update({k: str(v) for k, v in cfg.get("env", {}).items()})
    env.setdefault("NUM_WORKERS", "4")
    # validation_lq holds tinyface_helper.py: with PYTHONSAFEPATH set, Python does not add the script folder itself
    env["PYTHONPATH"] = os.pathsep.join(
        [repo, os.path.join(repo, "validation_lq")] + [p for p in [env.get("PYTHONPATH")] if p])
    env.pop("PYTHONSAFEPATH", None)
    if cfg.get("env", {}).get("PETAL_ALPHA_MODE") == "sigmoid" and sigma:
        env["PETAL_ALPHA_TAU"] = str(sigma)
    json.dump({"run": run_name, "base_run": args.run, "cfg": cfg, "threshold": thr, "sigma": sigma, "ngpu": ngpu},
              open(os.path.join(out_dir, "config.json"), "w"), indent=2)

    # ------------------------------------------------------------------ train
    if cfg["kind"] == "train" and args.stage in ("all", "train") and not os.path.exists(os.path.join(out_dir, "DONE")):
        bpg = args.batch_per_gpu or (32 if cfg.get("lora") else 16)
        bpg = min(bpg, args.total_batch // ngpu)
        acc = max(args.total_batch // (bpg * ngpu), 1)
        stats = json.load(open(os.path.join(args.data_root, "tinyface_stats.json")))
        cmd = ["torchrun", f"--nproc_per_node={ngpu}", "--master_port=29517", cfg["script"],
               "--network", cfg["network"], "--head", "partial_fc", "--output", out_dir,
               "--margin_list", MARGINS[cfg["loss"]], "--batch-size", str(bpg), "--gradient_acc", str(acc),
               "--optimizer", "adamw", "--weight_decay", str(cfg["wd"]),
               "--rec", os.path.join(args.data_root, "tinyface_train_112"),
               "--num_classes", str(stats["num_classes"]), "--num_image", str(stats["num_image"]),
               "--num_epoch", str(args.epochs or cfg["epochs"]), "--lr", str(cfg["lr"]), "--fp16",
               "--warmup_epoch", str(cfg["warmup"]), "--image_size", "120", "--seed", str(cfg["seed"]),
               "--num_workers", env["NUM_WORKERS"], "--verbose", "100000000",
               "--load_pretrained", os.path.join(args.weights, cfg["pre"])]
        if cfg.get("lora"):
            cmd += ["--use_lora", "--lora_rank", str(cfg["lora"])]
        if cfg.get("iqa"):
            cmd += ["--iqa", cfg["iqa"], "--threshold", str(thr)]
        if glob.glob(os.path.join(out_dir, "checkpoint_gpu_*.pt")):
            cmd += ["--resume", "True"]
            print("[runner] resuming from checkpoint")
        if cfg.get("iqa"):
            env["PETAL_ALPHA_LOG"] = os.path.join(out_dir, "alpha_train.csv")
        t0 = time.time()
        code, _ = run(cmd, env, log_path, args.dry_run, cwd=repo)
        env.pop("PETAL_ALPHA_LOG", None)
        if code != 0:
            sys.exit(f"training failed (code {code}), see {log_path}")
        if not args.dry_run:
            open(os.path.join(out_dir, "DONE"), "w").write(f"train_hours={(time.time() - t0) / 3600:.2f}\n")

    if args.stage == "train":
        return

    # ------------------------------------------------------------------ eval
    model_path = eval_model_path(cfg, out_dir, args.weights, args.dry_run)
    results_dir = os.path.join(os.path.dirname(model_path), "results")
    common = ["--model_load_path", model_path, "--model_type", cfg["network"], "--image_size", "120"]
    rank = cfg.get("lora")
    if rank == "auto":
        rank = 8 if args.dry_run else detect_lora_rank(model_path)
        print(f"[runner] LoRA rank read from checkpoint: {rank}")
    if rank:
        common += ["--use_lora", "--lora_rank", str(rank)]
    iqa_args = ["--iqa", cfg["iqa"], "--threshold", str(thr)] if cfg.get("iqa") else []
    suffix = "_iqa" if cfg.get("iqa") else ""
    metrics = {"run": run_name, "base_run": args.run, "seed": cfg.get("seed"), "threshold": thr, "lora_rank": rank}
    if cfg.get("iqa"):
        env["PETAL_ALPHA_LOG"] = os.path.join(out_dir, "alpha_eval.csv")
        if os.path.exists(env["PETAL_ALPHA_LOG"]) and not args.dry_run:
            os.remove(env["PETAL_ALPHA_LOG"])      # the log is appended to: a repeated eval starts a new one

    cmd = [sys.executable, f"validation_lq/validate_tinyface{suffix}.py", "--data_root", args.data_root,
           "--batch_size", str(args.eval_batch)] + common + iqa_args
    code, _ = run(cmd, env, log_path, args.dry_run, cwd=repo)
    if code == 0 and not args.dry_run:
        import pandas as pd
        df = pd.read_csv(glob.glob(os.path.join(results_dir, "tinyface_*.csv"))[0])
        metrics["tinyface"] = {f"rank{int(r)}": round(float(v) * 100, 2) for r, v in zip(df["rank"], df["values"])}
        for f in ("tinyface_features.npy", "tinyface_norms.npy", "tinyface_image_paths.txt"):
            if os.path.exists(os.path.join(results_dir, f)):
                shutil.copy(os.path.join(results_dir, f), os.path.join(out_dir, f))

    if not args.skip_hq:
        env["PETAL_HQ_DUMP"] = out_dir
        if os.path.exists(os.path.join(out_dir, "hq_scores.npz")):
            os.remove(os.path.join(out_dir, "hq_scores.npz"))
        cmd = [sys.executable, f"validation_hq/validate_hq{suffix}.py",
               "--data_root", os.path.join(args.data_root, "HQ_val"), "--val_targets", ",".join(HQ_TARGETS),
               "--batch_size", str(args.eval_batch)] + common + iqa_args
        code, text = run(cmd, env, log_path, args.dry_run, cwd=repo)
        if code == 0 and not args.dry_run:
            hq = {m.group(1): round(float(m.group(2)) * 100, 2)
                  for m in re.finditer(r"\[(\w+)\] Accuracy: ([0-9.]+)", text)}
            metrics["hq"] = hq

    if not args.dry_run:
        metrics["paper"] = P.get(args.run)
        try:  # C2: EER / TAR@FAR / dev-threshold / CMC; never lose metrics.json because of it
            import bio_metrics
            rep, _ = bio_metrics.process_run(out_dir, args.data_root, far_op=args.far)
            metrics["bio"] = {"tinyface": rep.get("tinyface", {}).get("verification"),
                              "hq_eer": {k: v["EER_%"] for k, v in rep.get("hq", {}).items()}}
        except Exception as e:  # noqa: BLE001
            print("[runner] bio_metrics failed:", repr(e))
        json.dump(metrics, open(os.path.join(out_dir, "metrics.json"), "w"), indent=2)
        print(json.dumps(metrics, indent=2))
        if args.cleanup and cfg["kind"] == "train":
            for f in glob.glob(os.path.join(out_dir, "checkpoint_gpu_*.pt")):
                os.remove(f)
            _save_lora_only(model_path, os.path.join(out_dir, "lora_only.pt"))


def eval_model_path(cfg, out_dir, weights, dry):
    """Checkpoint to evaluate, placed so that the official scripts can write <dir>/results/ (weights may sit
    in read-only /kaggle/input). Trained runs whose full model was removed are rebuilt from lora_only.pt."""
    if cfg["kind"] == "train":
        mp = os.path.join(out_dir, "model.pt")
        lo = os.path.join(out_dir, "lora_only.pt")
        if not os.path.exists(mp) and os.path.exists(lo) and not dry:
            restore_model(os.path.join(weights, cfg["pre"], "model.pt"), lo, mp)
            print("[runner] model.pt rebuilt from pretrained + lora_only.pt")
        return mp
    src = os.path.abspath(os.path.join(weights, cfg["pre"], "model.pt"))
    link_dir = os.path.join(out_dir, "_ckpt")
    os.makedirs(link_dir, exist_ok=True)
    dst = os.path.join(link_dir, "model.pt")
    if not dry and not os.path.exists(dst):
        try:
            os.symlink(src, dst)
        except OSError:
            shutil.copy(src, dst)
    return dst


def detect_lora_rank(model_path):
    import torch
    try:
        sd = torch.load(model_path, map_location="cpu", mmap=True)
    except TypeError:
        sd = torch.load(model_path, map_location="cpu")
    for k, v in sd.items():
        if "trainable_lora_down" in k and k.endswith("weight"):
            return int(v.shape[0])
    return None


def _save_lora_only(model_path, dst):
    """Keep only the trainable LoRA weights (~MBs) instead of the 855 MB full model (Kaggle disk is 20 GB)."""
    import torch
    sd = torch.load(model_path, map_location="cpu")
    # LoRA tensors + BatchNorm running statistics (frozen BN layers still update their buffers in train mode)
    keep = {k: v for k, v in sd.items()
            if "trainable_lora" in k or "running_" in k or "num_batches_tracked" in k}
    if any("trainable_lora" in k for k in keep):  # LoRA runs: full model = pretrained + these tensors
        torch.save(keep, dst)
        os.remove(model_path)
        print(f"[runner] kept {len(keep)} LoRA/BN tensors in {dst}, removed full model")


def restore_model(pretrained_pt, lora_only_pt, dst):
    """Rebuild a full model.pt from the pretrained HF checkpoint + lora_only.pt (for later analysis)."""
    import torch
    sd = torch.load(pretrained_pt, map_location="cpu")
    sd.update(torch.load(lora_only_pt, map_location="cpu"))
    torch.save(sd, dst)
    return dst


if __name__ == "__main__":
    main()

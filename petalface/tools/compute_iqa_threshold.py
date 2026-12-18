"""
Paper Sec. 3.2: "we sample l = 1000 images from the fine-tuning dataset ... threshold t = mu + sigma".
The official scripts leave --threshold as a placeholder, so we compute it here.

The images go through the SAME preprocessing as train_iqa.py (resize 120, [-1,1] normalisation) because
the official code feeds that tensor to pyiqa ("raw" input). We also report the statistics for the
[0,1] "unit" input used by improvement P1.

Output: <data_root>/iqa_threshold.json  e.g. {"cnniqa": {"raw": {"mu":..,"sigma":..,"t":..,"median":..}, "unit": {...}}}
"""
import argparse
import json
import os
import random

import numpy as np
import torch
from PIL import Image
from torchvision import transforms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_dir", required=True, help="<data_root>/tinyface_train_112")
    ap.add_argument("--out", required=True, help="json file")
    ap.add_argument("--iqa", nargs="+", default=["cnniqa", "brisque"])
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--image_size", type=int, default=120)
    ap.add_argument("--seed", type=int, default=19)
    args = ap.parse_args()

    import pyiqa
    random.seed(args.seed)
    files = []
    for d, _, fs in os.walk(args.train_dir):
        files += [os.path.join(d, f) for f in fs if f.lower().endswith((".jpg", ".png"))]
    files = random.sample(sorted(files), min(args.n, len(files)))
    tf = transforms.Compose([transforms.Resize((args.image_size, args.image_size)), transforms.ToTensor(),
                             transforms.Normalize([0.5] * 3, [0.5] * 3)])
    x = torch.stack([tf(Image.open(f).convert("RGB")) for f in files]).cuda()

    result = json.load(open(args.out)) if os.path.exists(args.out) else {}
    for name in args.iqa:
        metric = pyiqa.create_metric(name).cuda()
        # "raw" feeds the [-1,1] tensor like the official code; new pyiqa (e.g. 0.1.16 on Kaggle) asserts inputs are in [0,1]
        metric.check_input_range = False
        result[name] = {"lower_better": bool(metric.lower_better)}
        for mode, inp in (("raw", x), ("unit", (x * 0.5 + 0.5).clamp(0, 1))):
            scores = []
            with torch.no_grad():
                for i in range(0, len(inp), 64):
                    scores.append(metric(inp[i:i + 64]).reshape(-1).float().cpu())
            s = torch.cat(scores).numpy()
            result[name][mode] = dict(mu=float(s.mean()), sigma=float(s.std()), t=float(s.mean() + s.std()),
                                      median=float(np.median(s)), min=float(s.min()), max=float(s.max()),
                                      # what the official alpha formula gives on these samples
                                      alpha_official_min=float(0.5 + s.min() - (s.mean() + s.std())),
                                      alpha_official_max=float(0.5 + s.max() - (s.mean() + s.std())))
        print(name, json.dumps(result[name], indent=1))
    json.dump(result, open(args.out, "w"), indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()

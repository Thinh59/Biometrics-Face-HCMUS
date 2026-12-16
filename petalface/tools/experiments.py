# """
# Registry of every PETALface experiment we (re)run. One entry = one row of a paper table.

# Fields
#   table     which paper table / our improvement block the row belongs to
#   kind      "eval"  : evaluate an existing checkpoint (HF weights)
#             "train" : fine-tune on TinyFace, then evaluate
#   pre       HF folder of the starting checkpoint (kartiknarayan/PETALface/<pre>/model.pt)
#   script    train.py (Full-FT / static LoRA) | train_iqa.py (PETALface twin-LoRA)
#   network   swin_256new (no IQA) | swin_256new_iqa (PETALface)
#   loss      cosface | arcface
#   lora      None (full fine-tuning) or LoRA rank
#   iqa       None | cnniqa | brisque
#   iqa_input raw (official) | unit (improvement)
#   thr       which statistic of tools/compute_iqa_threshold.py to use: "t" (=mu+sigma, paper) | "median"
#   env       extra environment variables (see tools/petal_ext.py)
#   lr        learning rate (official script 5e-4; paper text says 4e-5 -> run IMP-LR checks it)
#   prio      1 = must (Seminar 2 core), 2 = should, 3 = nice to have
#   paper     reference numbers from the paper (TinyFace R1/R5/R10, HQ accuracies)
# """

# MARGINS = {"cosface": "1.0,0.0,0.4", "arcface": "1.0,0.5,0.0"}
# HQ_TARGETS = ["lfw", "cfp_fp", "cplfw", "agedb_30", "calfw", "cfp_ff"]

# # ----------------------------------------------------------------------------------------------
# # Paper numbers (read from the WACV'25 paper, Tables 1, 3, 4, 5).  HQ order = HQ_TARGETS
# # ----------------------------------------------------------------------------------------------
# P = {
#     "T1-PRE-COS":   dict(tf=(72.74, 76.79, 79.18), hq=(99.78, 96.75, 93.76, 97.65, 95.98, 99.87)),
#     "T1-PRE-ARC":   dict(tf=(73.31, 76.68, 79.23), hq=(99.76, 96.77, 93.93, 97.35, 95.83, 99.87)),
#     "T1-FFT-COS":   dict(tf=(71.32, 76.42, 79.45), hq=(98.50, 89.52, 84.88, 85.10, 89.15, 97.55)),
#     "T1-FFT-ARC":   dict(tf=(71.11, 76.63, 79.96), hq=(98.31, 88.94, 84.00, 83.45, 88.33, 97.14)),
#     "T1-LORA-COS":  dict(tf=(75.37, 78.88, 82.02), hq=(99.65, 96.61, 93.38, 97.35, 95.75, 99.84)),
#     "T1-LORA-ARC":  dict(tf=(75.64, 78.99, 81.43), hq=(99.73, 96.28, 93.20, 96.71, 95.68, 99.74)),
#     "T1-PETAL-COS": dict(tf=(75.45, 79.05, 81.19), hq=(99.68, 96.61, 93.50, 97.40, 95.76, 99.85)),
#     "T1-PETAL-ARC": dict(tf=(75.72, 78.86, 81.70), hq=(99.66, 96.37, 93.18, 96.45, 95.61, 99.80)),
#     "T1-PETAL-ARC12M": dict(tf=(76.66, 79.64, 81.38), hq=(99.76, 97.31, 94.25, 98.08, 95.80, 99.91)),
#     # Table 3 (static LoRA, CosFace WF4M) -- "Attention" row = T1-LORA-COS setting
#     "T3-ATT":            dict(tf=(75.59, 78.83, 82.13), params="214.23M / 730k"),
#     "T3-ATT-MLP-PROJ-FEAT": dict(tf=(74.89, 78.64, 81.35), params="216.24M / 2737k"),
#     "T3-ATT-MLP-PROJ-RED-FEAT": dict(tf=(75.16, 78.64, 81.59), params="215.96M / 2455k"),
#     "T3-ATT-MLP-FEAT":   dict(tf=(75.21, 78.72, 81.06), params="215.96M / 2455k"),
#     "T3-ATT-FEAT":       dict(tf=(75.64, 78.86, 81.59), params="214.54M / 1041k"),
#     # Table 4 (rank sweep)
#     "T4-R2": dict(tf=(75.61, 79.02, 81.73)), "T4-R4": dict(tf=(75.56, 79.05, 81.59)),
#     "T4-R8": dict(tf=(75.64, 78.86, 81.59)), "T4-R16": dict(tf=(75.26, 79.15, 81.46)),
#     "T4-R32": dict(tf=(75.45, 78.94, 81.81)), "T4-R64": dict(tf=(75.05, 78.72, 81.08)),
#     "T4-R128": dict(tf=(75.24, 78.70, 81.22)),
#     # Table 5 (IQA ablation, CosFace WF4M)
#     "T5-BRISQUE": dict(tf=(75.16, 78.46, 80.90)),
#     "T5-CNNIQA":  dict(tf=(75.64, 78.86, 81.59)),
# }

# BASE_TRAIN = dict(kind="train", lr=5e-4, epochs=40, warmup=2, wd=0.1, seed=19, iqa=None,
#                   iqa_input="raw", thr="t", env={}, prio=1)


# def _r(**kw):
#     d = dict(BASE_TRAIN)
#     d.update(kw)
#     return d


# R = {}
# # ---------------------------------- Table 1 (Protocol 1, Swin-B) ------------------------------
# for L, pre in (("COS", "swin_cosface_webface4m"), ("ARC", "swin_arcface_webface4m")):
#     loss = "cosface" if L == "COS" else "arcface"
#     R[f"T1-PRE-{L}"] = dict(table="T1", kind="eval", pre=pre, network="swin_256new", lora=None, iqa=None,
#                             iqa_input="raw", thr="t", env={}, prio=1)
#     R[f"T1-FFT-{L}"] = _r(table="T1", pre=pre, script="train.py", network="swin_256new", loss=loss, lora=None)
#     R[f"T1-LORA-{L}"] = _r(table="T1", pre=pre, script="train.py", network="swin_256new", loss=loss, lora=8)
#     R[f"T1-PETAL-{L}"] = _r(table="T1", pre=pre, script="train_iqa.py", network="swin_256new_iqa", loss=loss,
#                             lora=8, iqa="cnniqa")
# R["T1-PETAL-ARC12M"] = _r(table="T1", pre="swin_arcface_webface12m", script="train_iqa.py",
#                           network="swin_256new_iqa", loss="arcface", lora=8, iqa="cnniqa", prio=2)
# R["T1-PRE-ARC12M"] = dict(table="T1", kind="eval", pre="swin_arcface_webface12m", network="swin_256new", lora=None,
#                           iqa=None, iqa_input="raw", thr="t", env={}, prio=2)
# # released fine-tuned checkpoints: sanity check of OUR evaluation pipeline (no training)
# R["T1-REL-ARC"] = dict(table="T1", kind="eval", pre="swin_arcface_webface4m_tinyface", network="swin_256new_iqa",
#                        lora=8, iqa="cnniqa", iqa_input="raw", thr="t", env={}, prio=1,
#                        note="released PETALface ArcFace; paper 75.72/78.86/81.70")
# R["T1-REL-COS"] = dict(table="T1", kind="eval", pre="swin_cosface_webface4m_tinyface", network="swin_256new_iqa",
#                        lora=8, iqa="cnniqa", iqa_input="raw", thr="t", env={}, prio=1,
#                        note="released PETALface CosFace; paper 75.45/79.05/81.19")

# # ---------------------------------- Table 3 (LoRA placement, static LoRA, CosFace) -------------
# COS4M = dict(pre="swin_cosface_webface4m", script="train.py", network="swin_256new", loss="cosface", lora=8)
# for rid, targets in (("T3-ATT-FEAT", "feature"), ("T3-ATT-MLP-FEAT", "mlp,feature"),
#                      ("T3-ATT-MLP-PROJ-FEAT", "mlp,proj,feature"),
#                      ("T3-ATT-MLP-PROJ-RED-FEAT", "mlp,proj,reduction,feature")):
#     R[rid] = _r(table="T3", env={"PETAL_LORA_TARGETS": targets}, prio=2 if rid != "T3-ATT-FEAT" else 1, **COS4M)
# # "Attention" row == T1-LORA-COS (static LoRA in qkv only) -> reused, see collect_results.py

# # ---------------------------------- Table 4 (rank sweep on Attention+Feature) -------------------
# for r in (2, 4, 16, 32, 64, 128):
#     R[f"T4-R{r}"] = _r(table="T4", env={"PETAL_LORA_TARGETS": "feature"},
#                        prio=2 if r in (2, 16, 64) else 3, **{**COS4M, "lora": r})
# # rank 8 == T3-ATT-FEAT (reused)

# # ---------------------------------- Table 5 (IQA estimator, PETALface CosFace) ------------------
# R["T5-BRISQUE"] = _r(table="T5", pre="swin_cosface_webface4m", script="train_iqa.py", network="swin_256new_iqa",
#                      loss="cosface", lora=8, iqa="brisque", prio=2)
# # CNN-IQA row == T1-PETAL-COS ; CR-FIQA row and ViT rows: not reproducible (no released ViT / integration)

# # ---------------------------------- Improvements (ours) ----------------------------------------
# PET_COS = dict(pre="swin_cosface_webface4m", script="train_iqa.py", network="swin_256new_iqa", loss="cosface",
#                lora=8, iqa="cnniqa")
# R["IMP-P1a-UNIT"] = _r(table="IMP", iqa_input="unit", env={"PETAL_IQA_INPUT": "unit"}, prio=1, **PET_COS,
#                        note="feed pyiqa the [0,1] image it expects (official code feeds [-1,1])")
# R["IMP-P1b-SIGMOID"] = _r(table="IMP", iqa_input="unit", env={"PETAL_IQA_INPUT": "unit", "PETAL_ALPHA_MODE": "sigmoid"},
#                           prio=1, **PET_COS, note="bounded alpha = sigmoid((q-t)/sigma) in (0,1) as the paper claims")
# R["IMP-P1c-CLIP"] = _r(table="IMP", iqa_input="unit", env={"PETAL_IQA_INPUT": "unit", "PETAL_ALPHA_MODE": "clip"},
#                        prio=2, **PET_COS, note="official formula clipped to [0,1]")
# R["IMP-P2-MEDIAN"] = _r(table="IMP", thr="median", prio=3, **PET_COS, note="threshold = median instead of mu+sigma")
# R["IMP-LR-4e-5"] = _r(table="IMP", lr=4e-5, prio=2, **PET_COS, note="paper text lr=4e-5 vs official script 5e-4")
# R["IMP-P1b-SIGMOID-ARC"] = _r(table="IMP", iqa_input="unit",
#                               env={"PETAL_IQA_INPUT": "unit", "PETAL_ALPHA_MODE": "sigmoid"}, prio=2,
#                               **{**PET_COS, "pre": "swin_arcface_webface4m", "loss": "arcface"})

# # ---------------------------------- Our own implementation (C5) -------------------------------
# # Same setting as T1-PETAL-*, but swin_256new_iqa is built by ours/petal_ours.py (PETAL_IMPL=ours).
# # ours/test_equivalence.py proves both models are numerically equal for the same weights, so any gap in
# # these rows comes from training randomness, not from the implementation.
# R["OURS-PETAL-COS"] = _r(table="OURS", env={"PETAL_IMPL": "ours"}, prio=2, **PET_COS,
#                          note="our re-implementation, CosFace")
# R["OURS-PETAL-ARC"] = _r(table="OURS", env={"PETAL_IMPL": "ours"}, prio=2,
#                          **{**PET_COS, "pre": "swin_arcface_webface4m", "loss": "arcface"},
#                          note="our re-implementation, ArcFace")
# R["OURS-REL-ARC"] = dict(R["T1-REL-ARC"], table="OURS", env={"PETAL_IMPL": "ours"},
#                          note="released ArcFace checkpoint loaded into OUR model: must equal T1-REL-ARC")

# # ---------------------------------- Cross-dataset (BRIAR-fine-tuned checkpoints) ---------------
# # The authors also release PETALface fine-tuned on BRIAR (we cannot get BRIAR). We evaluate them on what
# # we have (TinyFace, HQ sets, QMUL-SurvFace via PF05). The IQA threshold is OUR TinyFace threshold (the
# # BRIAR one is not published) -> stated as a deviation. LoRA rank is read from the checkpoint.
# for tag, pre in (("4M", "swin_cosface_webface4m_briar"), ("12M", "swin_cosface_webface12m_briar")):
#     R[f"XD-BRIAR-COS{tag}"] = dict(table="XD", kind="eval", pre=pre, network="swin_256new_iqa", lora="auto",
#                                    iqa="cnniqa", iqa_input="raw", thr="t", env={}, prio=3,
#                                    note="released PETALface fine-tuned on BRIAR, threshold from TinyFace")
# R["T1-PRE-COS12M"] = dict(R["T1-PRE-ARC12M"], pre="swin_cosface_webface12m", prio=3)

# REUSE = {  # rows of a paper table that are the same experiment as another run
#     "T3-ATT": "T1-LORA-COS", "T4-R8": "T3-ATT-FEAT", "T5-CNNIQA": "T1-PETAL-COS",
# }

# if __name__ == "__main__":
#     for k, v in R.items():
#         print(f"{k:28s} {v['table']:4s} {v['kind']:5s} prio={v['prio']}  {v.get('note', '')}")
#     print(len(R), "runs;", sum(v['kind'] == 'train' for v in R.values()), "training runs")

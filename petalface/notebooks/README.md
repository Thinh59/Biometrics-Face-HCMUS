# Notebook PETALface: chạy ở đâu

**Không dùng Kaggle RTX Pro 6000, không gắn dữ liệu cuộc thi vào notebook.** Mỗi người chỉ dùng một tài khoản Kaggle của mình.

| Thư mục | Notebook | Chạy ở đâu | Ai |
|---|---|---|---|
| `notebooks/` | PF00b | Kaggle T4, Internet ON | Trọng Hoà |
| `notebooks/` | PF01, PF03 | Kaggle T4, Internet ON | Thuý Quy |
| `notebooks/` | PF02 | Kaggle **T4 x2**, Internet ON | Trọng Hoà, Gia Bảo, Hồng Thanh, Như Quỳnh, Thuý Quy |
| `notebooks/` | PF04 | Kaggle T4, Internet ON | Hồng Thanh |
| `notebooks/` | PF05 | Kaggle T4, Internet ON | Như Quỳnh |
| `colab/` | `PF02_colab.ipynb` | Google Colab T4 (dự phòng) | Châu Thịnh |
| `molab/` | `PF02_molab.py` | molab RTX Pro 6000 (cần được cấp GPU) | Châu Thịnh |
| `notebooks/` | PF00, PF90 | **ngừng dùng**, không cần chạy lại | – |

ScoreNorm (`scorenorm/notebooks/`, SN00–SN05): Kaggle CPU, Internet ON, không thay đổi.

## File còn ở dạng comment: ai bỏ comment, hạn nào

| Hạn | Thành viên | File |
|---|---|---|
| 21/12 (trễ, làm ngay) | Trọng Hoà | `scorenorm/notebooks/SN02_balanced_and_FSN.ipynb` |
| 23/12 | Như Quỳnh | `scorenorm/sn_extras/bio_plots.py`; `scorenorm/notebooks/SN05_bio_metrics_det.ipynb` |
| 23/12 | Châu Thịnh | `petalface/tools/prepare_data_adaface.py`; `petalface/molab/PF02_molab.py`; `petalface/colab/PF02_colab.ipynb` |
| 27/12 | Gia Bảo | `petalface/tools/quality_score_norm.py` |
| 27/12 | Thuý Quy | `petalface/notebooks/PF03_collect_analyze_P3.ipynb` |
| 04/01 | Hồng Thanh | `petalface/tools/infer_lib.py`, `petalface/tools/demo_verify.py`; `petalface/notebooks/PF04_demo_enroll_verify.ipynb` |
| 04/01 | Như Quỳnh | `petalface/tools/prepare_survface.py`, `petalface/tools/eval_pairs.py`; `petalface/notebooks/PF05_cross_dataset_survface.ipynb` |

Cách làm: `git pull` → bỏ comment (file .py: Cmd+A, Cmd+/; notebook: từng code cell) → `python tools/check_restore.py --who "<tên>"` → commit + push từng file.

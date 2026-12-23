# Notebook PETALface: chạy ở đâu

**Không dùng Kaggle RTX Pro 6000, không gắn dữ liệu cuộc thi vào notebook.** Mỗi người chỉ dùng một tài khoản Kaggle của mình.

| Thư mục | Notebook | Chạy ở đâu | Ai |
|---|---|---|---|
| `notebooks/` | PF00b | Kaggle T4, Internet ON | Trọng Hoà |
| `notebooks/` | PF01, PF03 | Kaggle T4, Internet ON | Thuý Quy |
| `notebooks/` | PF02 | Kaggle **T4 x2**, Internet ON | Trọng Hoà, Gia Bảo, Hồng Thanh, Như Quỳnh, Thuý Quy |
| `notebooks/` | PF04 | Kaggle T4, Internet ON | Hồng Thanh |
| `notebooks/` | PF05 | Kaggle T4, Internet ON | Như Quỳnh |
| `notebooks/colab_molab/` | `colab_PF02_runner.ipynb` | Google Colab T4 (dự phòng) | Châu Thịnh |
| `notebooks/colab_molab/` | `molab_PF02_runner.py` | molab RTX Pro 6000 (cần được cấp GPU) | Châu Thịnh |
| `notebooks/` | PF00, PF90, `molab_PF_runner.py` | **ngừng dùng**, không cần chạy hay bỏ comment | – |

ScoreNorm (`scorenorm/notebooks/`, SN00–SN05): Kaggle CPU, Internet ON, không thay đổi.

Notebook còn ở dạng comment: `git pull`, bỏ comment, chạy `python tools/check_restore.py --who "<tên>"`, rồi commit + push như cũ.

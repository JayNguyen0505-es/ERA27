# ERA27 — Độ bất định của độ lớn động đất khi mạng trạm thưa và khi chuyển vùng

Phần nghiên cứu tập trung của nhóm USTH ERA (VAST-Earthquake 4.0, hạng mục 5.1.1, có kiểm tra hệ quả cho 5.1.2).

**Câu hỏi:** khi hệ thống báo "M 3,2 ± 0,1", khoảng ± đó có đáng tin không khi chỉ còn k = 2, 3, 5, 10 trạm,
và khi dùng mô hình ở một vùng mới? Nếu không, cần bao nhiêu trận địa phương để hiệu chỉnh lại?

Kết quả và giải thích: [`results/SUMMARY_VI.md`](results/SUMMARY_VI.md) (1 trang), [`results/REPORT.md`](results/REPORT.md) (đầy đủ).

## Cấu trúc thư mục

```
ERA27/
├── magnitude/                 5.1.1: từ sóng địa chấn tới độ lớn và khoảng bất định
│   ├── dl/                    mô hình độ lớn học sâu (MagNet-style), picker, đọc dữ liệu SeisBench
│   ├── e2e/                   tải dữ liệu FDSN, pipeline cả chuỗi, độ lớn Wood–Anderson (ML), chấm điểm
│   ├── loc/                   liên kết pha và định vị (dùng để có vị trí tự động)
│   ├── calib/                 mô hình sai số chung, conformal, bớt trạm, thước đo độ phủ
│   ├── config/regions.json    7 vùng: 6 vùng FDSN công khai và Tây Bắc Việt Nam (dữ liệu địa phương)
│   ├── tests/                 test tự động (38 test)
│   ├── train_magnitude.py     train mô hình độ lớn (AQ2009GM, InstanceGM)
│   ├── e2e_fetch.py           tải catalogue, trạm, sóng liên tục cho một vùng
│   ├── e2e_run.py             chạy cả chuỗi: đọc pha → liên kết → định vị → độ lớn
│   ├── e2e_selftest.py        chạy thử offline với dữ liệu giả lập
│   ├── e2e_magnitudes.py      độ lớn từng trạm cho mọi trận trong catalogue (ML và DL)
│   ├── ablation_summary.py    so sánh các cấu hình vị trí / thời điểm P
│   ├── prep_tables.py         lọc nhãn ML, tách bảng theo phương pháp ước lượng
│   ├── calibration_study.py   so sánh các cách tính khoảng bất định theo số trạm k
│   └── local_data_curve.py    đường cong "cần bao nhiêu trận địa phương"
├── shaking/                   5.1.2: hệ quả cho rung chấn
│   └── magnitude_to_shaking.py  đưa khoảng độ lớn qua BSSA14 → xác suất PGA vượt ngưỡng
├── scripts/dgx/               cài môi trường và hàng đợi chạy trên DGX Spark (có giới hạn RAM/GPU)
├── results/                   bảng (tables/), hình (figures/), báo cáo, script tạo bảng
└── docs/METHOD.md             phương pháp và bản đồ code
```

## Dữ liệu (công khai, không nằm trong repo)

| Bộ dữ liệu | Dùng cho | Nguồn |
|---|---|---|
| AQ2009GM (L'Aquila 2009, 1,26 triệu đoạn sóng) | train mô hình độ lớn | [SeisBench](https://seisbench.readthedocs.io/en/stable/pages/benchmark_datasets.html) |
| InstanceGM (Ý 2005–2020) | train mô hình thứ hai | SeisBench |
| Miền Trung Ý 15–17/11/2016, Marche 9–11/11/2022 | test chuyển vùng | [INGV FDSN](https://webservices.ingv.it/) |
| Ridgecrest 15–17/7/2019 | test khác quốc gia | [SCEDC FDSN](https://service.scedc.caltech.edu/) |
| Marradi 18–21/9/2023, Calipatria 5–8/6/2021, Kawerau 18–21/3/2023 | test chuyển vùng sau 2020 | [Nguồn, kiểm chứng và trích dẫn](docs/data_sources.md) |

Dữ liệu sóng được tải về `data/e2e/<vùng>/` bằng `magnitude/e2e_fetch.py`; bộ dữ liệu SeisBench tải tự động vào `~/.seisbench`.

## Chạy

```
python -m venv .venv && source .venv/bin/activate
pip install -r magnitude/requirements.txt
python -m unittest discover -s magnitude/tests
python -m unittest discover -s shaking/tests
python magnitude/e2e_selftest.py
```

BSSA14 cần OpenQuake (`pip install --no-deps openquake.engine` rồi các thư viện nó báo thiếu); trên Linux ARM có thể thiếu GDAL.

Luồng đầy đủ (trên máy có GPU):

```
python magnitude/e2e_fetch.py --region ridgecrest
python magnitude/train_magnitude.py --dataset AQ2009GM --epochs 40 --device cuda --out magnitude/outputs/magnitude/AQ2009GM_gauss
python magnitude/e2e_magnitudes.py --run data/e2e/ridgecrest --magnitude-model magnitude/outputs/magnitude/AQ2009GM_gauss/model.pt --loc-source ref --p-source analyst --out magnitude/outputs/station/ridgecrest
python magnitude/prep_tables.py --src magnitude/outputs/station/ridgecrest --out-prefix magnitude/outputs/tables/ridgecrest
python magnitude/local_data_curve.py --source magnitude/outputs/magnitude/AQ2009GM_gauss/dev_predictions.csv --target magnitude/outputs/tables/ridgecrest_dl.csv --estimator dl --out magnitude/outputs/calibration/curve_ridgecrest
python shaking/magnitude_to_shaking.py --events magnitude/outputs/calibration/transfer_ridgecrest/events.csv.gz --out magnitude/outputs/calibration/transfer_ridgecrest/shaking
python results/make_tables.py
```

Các script trong `scripts/dgx/` là hàng đợi đã dùng trên DGX Spark; mọi job đi qua `guard.sh` (chờ đủ RAM, một job train GPU một lúc, dừng job của mình nếu RAM thấp).

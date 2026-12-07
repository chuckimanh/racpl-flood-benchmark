# SAR Flood Mapping Benchmark (U-Net, Cross-Modal KD, TopoDec-KD, RA-CPL)

Mã nguồn thực nghiệm đối sánh bốn mô hình phân đoạn ngập lụt từ ảnh Sentinel-1 SAR và Copernicus GLO-30 DEM (30 m) không rò rỉ dữ liệu, lặp 3 seed (`42, 102, 202`):

1. **U-Net Thuần (`PureUNet`)**: 2 kênh radar (`VV, VH`), không tiền huấn luyện.
2. **Cross-Modal KD**: 10 kênh (7 đặc trưng SAR + 3 kênh Copernicus DEM), chắt lọc xác suất `p_T` từ `OpticalTeacherUNet`.
3. **TopoDec-KD (`TopoDecStudentUNet`)**: 10 kênh SAR + Copernicus DEM, chắt lọc toàn mạng với mặt nạ `M_KD` (`w_rel >= 0.30`, `VV > -34.5 dB`), che 50% đặc trưng nút cổ chai, tương phản Prototype 3 lớp, hồi quy biên `|SDF| < 0.3` và tách pha phổ 2D-FFT.
4. **RA-CPL (`RACPLRadarUNet`)**: 10 kênh SAR + Copernicus DEM, chỉ tiền huấn luyện bộ mã hóa `E_SAR` với dự đoán vùng che `60%` và trọng số mềm `w_rel = (1 - p_cloud) * exp(-delta_t / 3.0)`.

## Cấu trúc thư mục

```text
racpl-flood-benchmark/
├── models/
│   ├── unet.py                            # PureUNet, ResSE blocks, hàm tạo 10 kênh SAR + DEM
│   └── racpl.py                           # RadarEncoder, CrossModalPredictor, RACPLRadarUNet, w_rel
├── scripts/
│   ├── stage1_prepare_clean_dem_data.py   # Lọc 195 ô Weak trùng tọa độ, tải Copernicus DEM 30 m, dựng kho S1-S2
│   ├── stage2_pretrain_models_v2.py       # Tiền huấn luyện 5.000 bước cố định (Cross-Modal KD, TopoDec-KD, RA-CPL)
│   └── stage3_finetune_eval_v2.py         # Tinh chỉnh 3 seed, chấm Sen1_90, Bolivia OOD, VGTB LOEO 3-fold, Ablation
├── results/
│   └── racpl_ami_v2_leakfree_report.json  # Kết quả 3 seed đã chạy để đối chiếu
├── data/
│   ├── vgtb/unosat_20201030/              # Nhãn kiểm định chuẩn quốc tế UNITAR-UNOSAT 30/10/2020 (Shapefile gốc + 4 GeoTIFF đã nắn lưới)
│   ├── vgtb/dataset_vgtb/labels/          # 3 tệp nhãn bán tự động cũ (SK2 10/2022, SK3 10/2020, SK4 11/2023) — chỉ giữ để tái lập báo cáo cũ
│   ├── vgtb/dataset_vgtb/previews/        # Ảnh xem trước 3 nhãn toàn cảnh VGTB
│   ├── vgtb/dataset_vgtb_v3/*/labels/     # 75 tệp nhãn ô 256x256 VGTB cắt từ nhãn bán tự động
│   └── Sen1Floods11_Full/                 # 446 LabelHand gán tay chuẩn, 446 JRCWaterHand, 4 split CSV và clean_splits_v2.json
└── requirements.txt
```

## Phân loại độ tin cậy các bộ nhãn trong repo

| Bộ nhãn | Đường dẫn | Nguồn gốc & độ tin cậy | Khuyến nghị sử dụng |
|---|---|---|---|
| **Sen1Floods11 Hand-Labeled** | `data/Sen1Floods11_Full/.../LabelHand` + `JRCWaterHand` | Nhãn gán tay chuẩn quốc tế (446 cảnh: 252 train, 89 valid, 90 test, 15 Bolivia OOD) | **Dùng làm ground truth chính thức** cho huấn luyện và đánh giá |
| **UNITAR-UNOSAT VGTB (30/10/2020)** | `data/vgtb/unosat_20201030/` (`raw_shp/` + 4 tệp `.tif`) | Bản đồ ngập vệ tinh chính thức `TC20201028VNM` (Quảng Nam & Đà Nẵng, tách sẵn `WaterExtent`, `FloodExtent`, `PermanentWater`, `AnalysisExtent`) | **Dùng làm ground truth độc lập** khi kiểm định tại Vu Gia - Thu Bồn |
| **Nhãn ngưỡng SAR VGTB (cũ)** | `data/vgtb/dataset_vgtb/labels/SK2..SK4_label.tif` & `dataset_vgtb_v3/*/labels/` | Nhãn bán tự động từ ngưỡng `VV_flood`, `ΔVV` và `slope <= 5°`. Đối chiếu với UNOSAT 30/10/2020 cho thấy `Precision = 80,2%`, `Recall = 47,1%`, `IoU = 42,2%` (toàn cảnh) và `IoU = 25,7%` (lũ mới); mặt nạ sông S2 07/2023 chỉ khớp `IoU = 2,5%` (xem `audit_sk3_vs_unosat20201030.png`) | Chỉ giữ để tái lập đúng số liệu báo cáo cũ; **không nên dùng làm ground truth mới** |

## Cài đặt môi trường

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Tải dữ liệu & checkpoint dựng sẵn (GitHub Release)

Do giới hạn kích thước tệp của Git, toàn bộ ảnh đầu vào VGTB và 6 checkpoint tiền huấn luyện Giai đoạn 2 được đóng gói sẵn tại mục Releases:
https://github.com/chuckimanh/racpl-flood-benchmark/releases/tag/v1.0-data-ckpts

- `stage2_pretrained_ckpts.zip` (`69,5 MB`): 6 checkpoint `.pt` (`topodec_kd.pt`, `cross_modal_kd.pt`, `racpl_full.pt`, `racpl_no_wtime.pt`, `racpl_no_wcloud.pt`, `racpl_unweighted.pt`) và `pretrain_summary_v2.json`. Giải nén vào `$PRETRAIN_V2_DIR`.
- `vgtb_data_complete.zip` (`531,0 MB`): 3 cảnh Sentinel-1 lũ VGTB (`2020/2022/2023`), DEM SRTM 30 m, ảnh S2 mùa khô 07/2023, 3 nhãn toàn cảnh (nhãn bán tự động từ biến động SAR trước/trong lũ kết hợp `slope <= 5°`) và 75 ô `256x256` LOEO (`images` + `labels`). Giải nén vào `$VGTB_DATA_DIR`.
- Các bộ công khai dung lượng lớn gồm `Sen1Floods11` (`S1Hand`/`S1Weak`), `Copernicus DEM GLO-30` (`5,3 GB`) và kho tiền huấn luyện `S1-S2` (`9,2 GB`) được tải tự động bằng `scripts/stage1_prepare_clean_dem_data.py`.

## Cấu hình đường dẫn dữ liệu

Cả 3 script đọc đường dẫn qua biến môi trường (nếu không đặt sẽ mặc định dùng thư mục `data/` bên trong repo):

- `SEN1_DIR`: thư mục gốc bộ dữ liệu **Sen1Floods11** (chứa `data/flood_events/...` và `splits/flood_handlabeled/...`).
- `COP_DEM_DIR`: thư mục lưu các mảnh **Copernicus GLO-30 DEM** (136 mảnh GeoTIFF tự động tải từ AWS S3 ở Stage 1).
- `PRETRAIN_V2_DIR`: thư mục lưu kho tiền huấn luyện S1-S2 (`chunks/`), cache Teacher (`teacher_cache/`) và checkpoint (`ckpts/`).
- `VGTB_DATA_DIR`: thư mục dữ liệu lưu vực Vu Gia - Thu Bồn cho đánh giá LOEO 3-fold (`dataset_vgtb_v3/`, `dataset_vgtb/labels/`, `vgtb_dem_srtm_30m.tif`, `Sentinel2_20230711_MuaKho_QuangMay_ThuBonVuGia.tif`).
- `OUT_JSON`: đường dẫn tệp JSON lưu kết quả cuối (mặc định `results/racpl_ami_v2_leakfree_report.json`).

Ví dụ thiết lập trên Linux:

```bash
export SEN1_DIR=/path/to/Sen1Floods11_Full
export COP_DEM_DIR=/path/to/Copernicus_DEM_GLO30
export PRETRAIN_V2_DIR=/path/to/RACPL_S1S2_V2_DEM
export VGTB_DATA_DIR=/path/to/vgtb_data
```

## Chạy pipeline

### 1. Chuẩn bị dữ liệu sạch kèm Copernicus DEM 30 m

```bash
python scripts/stage1_prepare_clean_dem_data.py
```

### 2. Tiền huấn luyện Giai đoạn 1 (cố định 5.000 bước)

Chạy riêng **TopoDec-KD** (tự động huấn luyện và lưu cache `OpticalTeacherUNet` ở lần chạy đầu):

```bash
python scripts/stage2_pretrain_models_v2.py --only topodec_kd
```

Hoặc chạy toàn bộ 6 nhánh (`cross_modal_kd`, `topodec_kd`, `racpl_full`, `racpl_no_wtime`, `racpl_no_wcloud`, `racpl_unweighted`):

```bash
python scripts/stage2_pretrain_models_v2.py
```

Mã nguồn `TopoDecStudentUNet` và hàm mất mát đầy đủ (Prototype + SDF + 2D-FFT + `M_KD`) nằm trong `scripts/stage2_pretrain_models_v2.py` (hàm `pretrain_topodec_kd_steps`).

### 3. Tinh chỉnh và kiểm định 3 seed

```bash
python scripts/stage3_finetune_eval_v2.py
```

Tệp `results/racpl_ami_v2_leakfree_report.json` lưu sẵn toàn bộ số liệu đo 3 seed (`42, 102, 202`) trên RTX 3050 4 GB để đối chiếu trực tiếp.


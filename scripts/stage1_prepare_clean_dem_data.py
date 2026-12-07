"""Stage 1: Data preparation (overlap filtering, Copernicus GLO-30 DEM, S1-S2 pretrain pool, Sen1Floods11 caches)."""

import concurrent.futures
import csv
import glob
import json
import math
import os
import random
import sys
import time
from datetime import datetime

import numpy as np
import rasterio
import requests
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import from_bounds

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
from models.racpl import compute_reliability_factor
from models.unet import build_sar_terrain_physics_features, compute_terrain_features

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

SEN1_DIR = os.environ.get("SEN1_DIR", os.path.join(REPO_ROOT, "data", "Sen1Floods11_Full"))
CLEAN_V2_DIR = os.path.join(SEN1_DIR, "clean_v2")
COP_DEM_DIR = os.environ.get("COP_DEM_DIR", os.path.join(REPO_ROOT, "data", "Copernicus_DEM_GLO30"))
PRETRAIN_V2_DIR = os.environ.get("PRETRAIN_V2_DIR", os.path.join(REPO_ROOT, "data", "RACPL_S1S2_V2_DEM"))
CHUNKS_V2_DIR = os.path.join(PRETRAIN_V2_DIR, "chunks")

os.makedirs(CLEAN_V2_DIR, exist_ok=True)
os.makedirs(COP_DEM_DIR, exist_ok=True)
os.makedirs(CHUNKS_V2_DIR, exist_ok=True)

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
PATCH_SIZE = 256
STRIDE = 160
READ_SIZE = 3200
TARGET_CLEAN_PAIRS = 12000

# 22 vùng thủy văn (LOẠI 3 đợt lũ test VGTB 2020/2022/2023 để đảm bảo 0% rò rỉ cho LOEO VGTB)
REGIONS_CLEAN = [
    ("VGTB_CentralVN_2023Dry", [107.60, 15.30, 108.35, 16.05], "2023-06-01T00:00:00Z/2023-08-30T23:59:59Z"),
    ("VGTB_CentralVN_2024Dry", [107.60, 15.30, 108.35, 16.05], "2024-04-15T00:00:00Z/2024-06-30T23:59:59Z"),
    ("VGTB_CentralVN_2024Storm", [107.60, 15.30, 108.35, 16.05], "2024-10-15T00:00:00Z/2024-11-10T23:59:59Z"),
    ("HaTinh_QuangBinh_2020", [105.90, 17.50, 106.70, 18.30], "2020-10-15T00:00:00Z/2020-11-15T23:59:59Z"),
    ("HaTinh_QuangBinh_Dry", [105.90, 17.50, 106.70, 18.30], "2023-06-01T00:00:00Z/2023-08-30T23:59:59Z"),
    ("ThuaThienHue_TamGiang", [107.20, 16.20, 107.90, 16.80], "2023-07-01T00:00:00Z/2023-09-01T23:59:59Z"),
    ("Mekong_AnGiang_Flood", [104.90, 10.20, 105.60, 10.90], "2023-09-15T00:00:00Z/2023-11-15T23:59:59Z"),
    ("Mekong_DongThap_Flood", [105.30, 10.30, 106.00, 10.95], "2022-09-15T00:00:00Z/2022-11-15T23:59:59Z"),
    ("Mekong_CanTho_Dry", [105.40, 9.70, 106.10, 10.30], "2024-02-01T00:00:00Z/2024-04-15T23:59:59Z"),
    ("Mekong_CaMau_Coast", [104.80, 8.80, 105.45, 9.45], "2023-02-01T00:00:00Z/2023-04-30T23:59:59Z"),
    ("RedRiverDelta_Hanoi", [105.60, 20.60, 106.35, 21.30], "2024-09-05T00:00:00Z/2024-09-25T23:59:59Z"),
    ("RedRiverDelta_NamDinh", [105.90, 20.00, 106.60, 20.60], "2023-05-01T00:00:00Z/2023-07-30T23:59:59Z"),
    ("TonleSap_Cambodia_Flood", [103.60, 12.60, 104.40, 13.30], "2023-09-15T00:00:00Z/2023-11-15T23:59:59Z"),
    ("ChaoPhraya_Thailand", [100.10, 14.00, 100.80, 14.70], "2022-09-15T00:00:00Z/2022-11-15T23:59:59Z"),
    ("Brahmaputra_India_Assam", [91.30, 25.90, 92.10, 26.60], "2023-06-15T00:00:00Z/2023-08-30T23:59:59Z"),
    ("Bangladesh_Sylhet_Flood", [91.40, 24.30, 92.10, 25.00], "2022-06-01T00:00:00Z/2022-07-30T23:59:59Z"),
    ("Ganga_Bihar_Flood", [85.30, 25.20, 86.00, 25.90], "2023-08-01T00:00:00Z/2023-09-30T23:59:59Z"),
    ("Indus_Pakistan_2022", [67.80, 26.20, 68.60, 27.00], "2022-08-15T00:00:00Z/2022-09-30T23:59:59Z"),
    ("Mississippi_USA_Flood", [-91.40, 32.20, -90.60, 33.00], "2023-03-01T00:00:00Z/2023-05-15T23:59:59Z"),
    ("Ebro_Spain_Basin", [-1.30, 41.40, -0.50, 42.10], "2023-02-01T00:00:00Z/2023-04-30T23:59:59Z"),
    ("Niger_Nigeria_Flood", [6.40, 7.50, 7.10, 8.20], "2022-09-15T00:00:00Z/2022-10-30T23:59:59Z"),
    ("Paraguay_River_Flood", [-58.00, -25.60, -57.30, -24.90], "2023-10-01T00:00:00Z/2023-11-30T23:59:59Z"),
    ("Danube_Europe_Flood", [18.50, 45.40, 19.30, 46.10], "2023-05-01T00:00:00Z/2023-07-15T23:59:59Z"),
    ("Irrawaddy_Myanmar_Flood", [95.00, 16.50, 95.80, 17.30], "2023-07-15T00:00:00Z/2023-09-30T23:59:59Z"),
    ("Yangtze_China_Poyang", [115.80, 28.80, 116.60, 29.60], "2023-06-15T00:00:00Z/2023-08-30T23:59:59Z"),
]


def cop_tile_name(lat: int, lon: int) -> str:
    ns = f"N{lat:02d}" if lat >= 0 else f"S{abs(lat):02d}"
    ew = f"E{lon:03d}" if lon >= 0 else f"W{abs(lon):03d}"
    return f"Copernicus_DSM_COG_10_{ns}_00_{ew}_00_DEM"


def cop_tile_path(lat: int, lon: int) -> str:
    return os.path.join(COP_DEM_DIR, f"{cop_tile_name(lat, lon)}.tif")


def cop_tile_missing_marker(lat: int, lon: int) -> str:
    return os.path.join(COP_DEM_DIR, f"{cop_tile_name(lat, lon)}.ocean404")


def download_one_cop_tile(lat_lon):
    lat, lon = lat_lon
    out_p = cop_tile_path(lat, lon)
    miss_p = cop_tile_missing_marker(lat, lon)
    if os.path.exists(out_p) or os.path.exists(miss_p):
        return (lat, lon, "cached")
    name = cop_tile_name(lat, lon)
    url = f"https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif"
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=60, stream=True)
            if r.status_code == 404:
                with open(miss_p, "w") as f:
                    f.write("404")
                return (lat, lon, "ocean404")
            r.raise_for_status()
            tmp = out_p + ".tmp"
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
            os.replace(tmp, out_p)
            return (lat, lon, "downloaded")
        except Exception as e:
            time.sleep(1.5 * (attempt + 1))
            last_err = str(e)
    return (lat, lon, f"error:{last_err}")


def warp_cop30_dem(dst_crs, dst_transform, dst_h: int, dst_w: int) -> np.ndarray:
    """Nối và chiếu lại Copernicus GLO-30 DEM cục bộ sang đúng lưới (dst_crs, dst_transform, dst_h, dst_w)."""
    dst_bounds = rasterio.transform.array_bounds(dst_h, dst_w, dst_transform)
    # array_bounds returns (south, west, north, east) or (left, bottom, right, top) depending on version -> use xy corners
    x0, y0 = dst_transform * (0, 0)
    x1, y1 = dst_transform * (dst_w, dst_h)
    left, right = min(x0, x1), max(x0, x1)
    bottom, top = min(y0, y1), max(y0, y1)
    wgs = transform_bounds(dst_crs, "EPSG:4326", left, bottom, right, top)

    out = np.zeros((dst_h, dst_w), dtype=np.float32)
    mask_filled = np.zeros((dst_h, dst_w), dtype=bool)

    for lat in range(math.floor(wgs[1]), math.floor(wgs[3]) + 1):
        for lon in range(math.floor(wgs[0]), math.floor(wgs[2]) + 1):
            tp = cop_tile_path(lat, lon)
            if not os.path.exists(tp):
                continue
            tmp = np.full((dst_h, dst_w), np.nan, dtype=np.float32)
            with rasterio.open(tp) as src:
                reproject(
                    source=rasterio.band(src, 1),
                    destination=tmp,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=dst_transform,
                    dst_crs=dst_crs,
                    resampling=Resampling.bilinear,
                    src_nodata=src.nodata,
                    dst_nodata=np.nan,
                )
            good = np.isfinite(tmp)
            out[good] = tmp[good]
            mask_filled |= good
    return out


def step_1a_filter_splits():
    out_json = os.path.join(CLEAN_V2_DIR, "clean_splits_v2.json")
    if os.path.exists(out_json):
        with open(out_json, "r", encoding="utf-8") as f:
            info = json.load(f)
        print(f"[Step 1A] Tái sử dụng {out_json}: clean_weak={len(info['clean_weak'])}, removed={info['removed_total']}", flush=True)
        return info

    s1_hand_dir = os.path.join(SEN1_DIR, "data", "flood_events", "HandLabeled", "S1Hand")
    s1_weak_dir = os.path.join(SEN1_DIR, "data", "flood_events", "WeaklyLabeled", "S1Weak")
    lbl_weak_dir = os.path.join(SEN1_DIR, "data", "flood_events", "WeaklyLabeled", "S2IndexLabelWeak")
    splits_dir = os.path.join(SEN1_DIR, "splits", "flood_handlabeled")

    def load_split(csv_name):
        items = []
        with open(os.path.join(splits_dir, csv_name), "r", encoding="utf-8") as f:
            for row in csv.reader(f):
                if not row:
                    continue
                sp = os.path.join(s1_hand_dir, row[0])
                if not os.path.exists(sp):
                    continue
                with rasterio.open(sp) as ds:
                    b = list(transform_bounds(ds.crs, "EPSG:4326", *ds.bounds))
                items.append({"s1": row[0], "lbl": row[1], "bbox": b})
        return items

    hand_train = load_split("flood_train_data.csv")
    hand_valid = load_split("flood_valid_data.csv")
    hand_test = load_split("flood_test_data.csv")
    hand_bolivia = load_split("flood_bolivia_data.csv")

    def overlaps(b1, b2):
        return not (b1[2] <= b2[0] or b1[0] >= b2[2] or b1[3] <= b2[1] or b1[1] >= b2[3])

    test_boxes = [x["bbox"] for x in hand_test]
    val_boxes = [x["bbox"] for x in hand_valid]
    bol_boxes = [x["bbox"] for x in hand_bolivia]

    weak_files = sorted(glob.glob(os.path.join(s1_weak_dir, "*.tif")))
    clean_weak = []
    ov_test = ov_val = ov_bol = removed_total = 0

    for wf in weak_files:
        bn = os.path.basename(wf)
        lbl_bn = bn.replace("_S1Weak.tif", "_S2IndexLabelWeak.tif")
        if not os.path.exists(os.path.join(lbl_weak_dir, lbl_bn)):
            continue
        with rasterio.open(wf) as ds:
            wb = list(transform_bounds(ds.crs, "EPSG:4326", *ds.bounds))
        ht = any(overlaps(wb, tb) for tb in test_boxes)
        hv = any(overlaps(wb, vb) for vb in val_boxes)
        hb = any(overlaps(wb, bb) for bb in bol_boxes)
        if ht:
            ov_test += 1
        if hv:
            ov_val += 1
        if hb:
            ov_bol += 1
        if ht or hv or hb:
            removed_total += 1
        else:
            clean_weak.append({"s1": bn, "lbl": lbl_bn, "bbox": wb})

    info = {
        "hand_train": hand_train,
        "hand_valid": hand_valid,
        "hand_test": hand_test,
        "hand_bolivia": hand_bolivia,
        "clean_weak": clean_weak,
        "weak_raw_total": len(weak_files),
        "overlap_test": ov_test,
        "overlap_valid": ov_val,
        "overlap_bolivia": ov_bol,
        "removed_total": removed_total,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print(
        f"[Step 1A] Xong lọc trùng S1Weak: raw={len(weak_files)} | trùng test={ov_test}, valid={ov_val}, "
        f"bolivia={ov_bol} | loại tổng={removed_total} | còn sạch={len(clean_weak)}",
        flush=True,
    )
    return info


def step_1b_download_all_cop30_dem(splits_info):
    tiles = set()

    def add_box(b):
        for lon in range(math.floor(b[0]), math.floor(b[2]) + 1):
            for lat in range(math.floor(b[1]), math.floor(b[3]) + 1):
                tiles.add((lat, lon))

    for key in ("hand_train", "hand_valid", "hand_test", "hand_bolivia", "clean_weak"):
        for item in splits_info[key]:
            add_box(item["bbox"])
    for _, bbox, _ in REGIONS_CLEAN:
        add_box(bbox)

    tiles = sorted(tiles)
    print(f"[Step 1B] Tổng số mảnh Copernicus GLO-30 (1x1 độ) cần thiết: {len(tiles)}", flush=True)
    t0 = time.time()
    stats = {"cached": 0, "downloaded": 0, "ocean404": 0, "error": 0}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for lat, lon, st in ex.map(download_one_cop_tile, tiles):
            if st.startswith("error"):
                stats["error"] += 1
                print(f"  WARN DEM ({lat},{lon}): {st}", flush=True)
            else:
                stats[st] += 1
    print(f"[Step 1B] Xong tải Copernicus DEM trong {time.time()-t0:.1f}s: {stats}", flush=True)


def get_pc_tokens():
    t1 = requests.get("https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-1-rtc", timeout=20).json()["token"]
    t2 = requests.get("https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a", timeout=20).json()["token"]
    return t1, t2


def parse_iso_date(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def find_s1_s2_pairs(bbox, dt_range, max_pairs=3):
    q_s2 = {"collections": ["sentinel-2-l2a"], "bbox": bbox, "datetime": dt_range, "limit": 20}
    q_s1 = {"collections": ["sentinel-1-rtc"], "bbox": bbox, "datetime": dt_range, "limit": 20}
    r2 = requests.post(STAC_URL, json=q_s2, timeout=25).json().get("features", [])
    r1 = requests.post(STAC_URL, json=q_s1, timeout=25).json().get("features", [])
    if not r2 or not r1:
        return []
    r2_sorted = sorted(r2, key=lambda x: x["properties"].get("eo:cloud_cover", 100.0))
    chosen, used_d2 = [], set()
    for f2 in r2_sorted:
        t2 = parse_iso_date(f2["properties"]["datetime"])
        d2 = t2.strftime("%Y-%m-%d")
        if d2 in used_d2:
            continue
        best_f1, best_dt = None, 999.0
        for f1 in r1:
            t1 = parse_iso_date(f1["properties"]["datetime"])
            dt = abs((t1 - t2).total_seconds()) / 86400.0
            if dt <= 6.0 and dt < best_dt:
                best_dt = dt
                best_f1 = f1
        if best_f1 is not None:
            chosen.append((best_f1, f2, best_dt))
            used_d2.add(d2)
        if len(chosen) >= max_pairs:
            break
    return chosen


def download_s1s2_dem_chunk(chunk_name, f1, f2, delta_t_days, bbox_wgs):
    out_npz = os.path.join(CHUNKS_V2_DIR, f"{chunk_name}.npz")
    if os.path.exists(out_npz):
        with np.load(out_npz) as z:
            return int(z["sar"].shape[0])

    t1_tok, t2_tok = get_pc_tokens()
    s2_bands = ["B02", "B03", "B04", "B08", "B11", "B12"]
    b2_url = f"{f2['assets']['B02']['href']}?{t2_tok}"
    with rasterio.open(b2_url) as ref:
        utm_b = transform_bounds("EPSG:4326", ref.crs, *bbox_wgs)
        inter = (
            max(utm_b[0], ref.bounds.left), max(utm_b[1], ref.bounds.bottom),
            min(utm_b[2], ref.bounds.right), min(utm_b[3], ref.bounds.top),
        )
        if inter[2] <= inter[0] or inter[3] <= inter[1]:
            return 0
        dst_crs = ref.crs
        dst_tf = rasterio.transform.from_bounds(*inter, width=READ_SIZE, height=READ_SIZE)
        pix_m = float(abs(dst_tf.a)) if abs(dst_tf.a) > 1.0 else 25.0

    s2_arr = np.zeros((6, READ_SIZE, READ_SIZE), dtype=np.float32)
    for bi, bname in enumerate(s2_bands):
        url = f"{f2['assets'][bname]['href']}?{t2_tok}"
        with rasterio.open(url) as src:
            win = from_bounds(*inter, transform=src.transform)
            raw = src.read(1, window=win, out_shape=(READ_SIZE, READ_SIZE), resampling=Resampling.bilinear).astype(np.float32)
            pos = raw[raw > 0]
            off = 1000.0 if (len(pos) > 0 and np.median(pos) >= 1200.0) else 0.0
            s2_arr[bi] = np.clip((raw - off) / 10000.0, 0.0, 1.0)

    scl_url = f"{f2['assets']['SCL']['href']}?{t2_tok}"
    with rasterio.open(scl_url) as src_scl:
        win = from_bounds(*inter, transform=src_scl.transform)
        scl = src_scl.read(1, window=win, out_shape=(READ_SIZE, READ_SIZE), resampling=Resampling.nearest)

    sar_arr = np.zeros((2, READ_SIZE, READ_SIZE), dtype=np.float32)
    for si, sname in enumerate(["vv", "vh"]):
        url = f"{f1['assets'][sname]['href']}?{t1_tok}"
        with rasterio.open(url) as src_s1:
            reproject(
                source=rasterio.band(src_s1, 1),
                destination=sar_arr[si],
                src_transform=src_s1.transform,
                src_crs=src_s1.crs,
                dst_transform=dst_tf,
                dst_crs=dst_crs,
                resampling=Resampling.bilinear,
                src_nodata=src_s1.nodata,
                dst_nodata=0.0,
            )

    for si, floor_db in [(0, -25.0), (1, -32.0)]:
        lin = sar_arr[si]
        valid_l = lin > 1e-6
        db = np.full(lin.shape, floor_db, dtype=np.float32)
        db[valid_l] = np.clip(10.0 * np.log10(lin[valid_l]), -35.0, 5.0)
        sar_arr[si] = db

    # Tính DEM/Slope/HAND thực từ Copernicus GLO-30 trên toàn lưới 3200x3200 (tránh hiệu ứng biên 256x256)
    dem_scene = warp_cop30_dem(dst_crs, dst_tf, READ_SIZE, READ_SIZE)
    dem_n, slp_n, hnd_n = compute_terrain_features(dem_scene, res_m=pix_m)
    terr_arr = np.stack([dem_n, slp_n, hnd_n], axis=0).astype(np.float32)

    p_sar, p_opt, p_terr, p_cloud_l, p_dt_l, p_wc_l, p_wt_l, p_wr_l = [], [], [], [], [], [], [], []
    for y0 in range(0, READ_SIZE - PATCH_SIZE + 1, STRIDE):
        for x0 in range(0, READ_SIZE - PATCH_SIZE + 1, STRIDE):
            y1, x1 = y0 + PATCH_SIZE, x0 + PATCH_SIZE
            sub_s1 = sar_arr[:, y0:y1, x0:x1]
            sub_s2 = s2_arr[:, y0:y1, x0:x1]
            if np.mean(sub_s1[0] > -24.5) < 0.50:
                continue
            # Loại bỏ các patch S2 đen mép ngay từ khâu tạo kho
            if sub_s2.max() <= 0.01 or np.mean(sub_s2 == 0) >= 0.05:
                continue
            sub_scl = scl[y0:y1, x0:x1]
            pc = float(np.mean(np.isin(sub_scl, [3, 8, 9, 10])))
            wc = max(0.0, 1.0 - pc)
            wt = math.exp(-abs(delta_t_days) / 3.0)
            wr = compute_reliability_factor(pc, delta_t_days, sigma_t=3.0)

            p_sar.append(sub_s1.astype(np.float16))
            p_opt.append(sub_s2.astype(np.float16))
            p_terr.append(terr_arr[:, y0:y1, x0:x1].astype(np.float16))
            p_cloud_l.append(np.float32(pc))
            p_dt_l.append(np.float32(delta_t_days))
            p_wc_l.append(np.float32(wc))
            p_wt_l.append(np.float32(wt))
            p_wr_l.append(np.float32(wr))

    if not p_sar:
        return 0
    np.savez_compressed(
        out_npz,
        sar=np.stack(p_sar, axis=0),
        opt=np.stack(p_opt, axis=0),
        terrain=np.stack(p_terr, axis=0),
        p_cloud=np.array(p_cloud_l, dtype=np.float32),
        delta_t=np.array(p_dt_l, dtype=np.float32),
        w_cloud=np.array(p_wc_l, dtype=np.float32),
        w_time=np.array(p_wt_l, dtype=np.float32),
        w_rel=np.array(p_wr_l, dtype=np.float32),
    )
    return len(p_sar)


def step_1c_build_s1s2_dem_pretrain_pool():
    existing = sorted(glob.glob(os.path.join(CHUNKS_V2_DIR, "*.npz")))
    total = 0
    for ep in existing:
        with np.load(ep) as z:
            total += int(z["sar"].shape[0])
    print(f"[Step 1C] Hiện có {total} cặp S1-S2+DEM sạch trong {len(existing)} chunks.", flush=True)
    if total >= TARGET_CLEAN_PAIRS:
        return total

    t0 = time.time()
    for reg_name, bbox, dt_range in REGIONS_CLEAN:
        if total >= TARGET_CLEAN_PAIRS:
            break
        try:
            pairs = find_s1_s2_pairs(bbox, dt_range, max_pairs=3)
            for idx, (f1, f2, dt_days) in enumerate(pairs):
                if total >= TARGET_CLEAN_PAIRS:
                    break
                cname = f"{reg_name}_p{idx+1}"
                out_npz = os.path.join(CHUNKS_V2_DIR, f"{cname}.npz")
                if os.path.exists(out_npz):
                    continue
                try:
                    n_add = download_s1s2_dem_chunk(cname, f1, f2, dt_days, bbox)
                    total += n_add
                    print(f"  [{cname}] +{n_add} cặp (dt={dt_days:.2f}d) -> Tổng={total} ({time.time()-t0:.0f}s)", flush=True)
                except Exception as e:
                    print(f"  WARN chunk {cname}: {e}", flush=True)
        except Exception as e:
            print(f"  WARN region {reg_name}: {e}", flush=True)

    print(f"[Step 1C] Hoàn tất kho S1-S2+DEM+SCL+Delta_t: {total} cặp sạch.", flush=True)
    return total


def build_hand_split_cache(name: str, items: list, is_weak: bool = False):
    out_dir = os.path.join(CLEAN_V2_DIR, name)
    os.makedirs(out_dir, exist_ok=True)
    meta_p = os.path.join(out_dir, "meta.json")
    if os.path.exists(meta_p):
        with open(meta_p, "r") as f:
            m = json.load(f)
        print(f"[Step 1D] Tái sử dụng cache {name}: N={m['n']}, shape={m['shape']}", flush=True)
        return

    n = len(items)
    size = 256 if is_weak else 512
    x10_p = os.path.join(out_dir, "x10_fp16.dat")
    y_p = os.path.join(out_dir, "y_i8.dat")
    jrc_p = os.path.join(out_dir, "jrc_u8.dat") if not is_weak else None

    x_mm = np.memmap(x10_p, dtype=np.float16, mode="w+", shape=(n, 10, size, size))
    y_mm = np.memmap(y_p, dtype=np.int8, mode="w+", shape=(n, 1, size, size))
    jrc_mm = np.memmap(jrc_p, dtype=np.uint8, mode="w+", shape=(n, 1, size, size)) if jrc_p else None

    s1_dir = os.path.join(SEN1_DIR, "data", "flood_events", "WeaklyLabeled" if is_weak else "HandLabeled", "S1Weak" if is_weak else "S1Hand")
    lbl_dir = os.path.join(SEN1_DIR, "data", "flood_events", "WeaklyLabeled" if is_weak else "HandLabeled", "S2IndexLabelWeak" if is_weak else "LabelHand")
    jrc_dir = os.path.join(SEN1_DIR, "data", "flood_events", "HandLabeled", "JRCWaterHand")

    t0 = time.time()
    names_list = []
    for i, it in enumerate(items):
        sp = os.path.join(s1_dir, it["s1"])
        lp = os.path.join(lbl_dir, it["lbl"])
        names_list.append(it["s1"])
        with rasterio.open(sp) as s, rasterio.open(lp) as l:
            H, W = s.height, s.width
            vv = s.read(1).astype(np.float32)
            vh = s.read(2).astype(np.float32)
            y2d = l.read(1).astype(np.int8)
            dem_full = warp_cop30_dem(s.crs, s.transform, H, W)
            # Tính độ phân giải mét xấp xỉ
            if s.crs and s.crs.is_geographic:
                res_m = float(abs(s.transform.a)) * 111320.0
            else:
                res_m = float(abs(s.transform.a))
            if res_m <= 1.0 or res_m > 200.0:
                res_m = 10.0

        y2d[(y2d == 255) | (y2d < 0)] = -1
        x10_full = build_sar_terrain_physics_features(vv, vh, dem=dem_full, res_m=res_m)

        if is_weak:
            # Cắt cửa sổ 256x256 tại tâm ảnh (ổn định, tái lập) sau khi đã tính HAND trên toàn cảnh 512x512
            y0 = max((H - 256) // 2, 0)
            x0 = max((W - 256) // 2, 0)
            x_crop = x10_full[:, y0:y0 + 256, x0:x0 + 256]
            y_crop = y2d[y0:y0 + 256, x0:x0 + 256]
            out_x = np.zeros((10, 256, 256), dtype=np.float32)
            out_y = np.full((256, 256), -1, dtype=np.int8)
            ch, cw = min(x_crop.shape[1], 256), min(x_crop.shape[2], 256)
            out_x[:, :ch, :cw] = x_crop[:, :ch, :cw]
            out_y[:ch, :cw] = y_crop[:ch, :cw]
            x_mm[i] = out_x.astype(np.float16)
            y_mm[i, 0] = out_y
        else:
            out_x = np.zeros((10, 512, 512), dtype=np.float32)
            out_y = np.full((512, 512), -1, dtype=np.int8)
            ch, cw = min(H, 512), min(W, 512)
            out_x[:, :ch, :cw] = x10_full[:, :ch, :cw]
            out_y[:ch, :cw] = y2d[:ch, :cw]
            x_mm[i] = out_x.astype(np.float16)
            y_mm[i, 0] = out_y

            jp = os.path.join(jrc_dir, it["s1"].replace("_S1Hand.tif", "_JRCWaterHand.tif"))
            out_j = np.zeros((512, 512), dtype=np.uint8)
            if os.path.exists(jp):
                with rasterio.open(jp) as jd:
                    ja = jd.read(1)
                out_j[:min(ja.shape[0], 512), :min(ja.shape[1], 512)] = (ja[:min(ja.shape[0], 512), :min(ja.shape[1], 512)] == 1).astype(np.uint8)
            jrc_mm[i, 0] = out_j

        if (i + 1) % 500 == 0 or (i + 1) == n:
            print(f"  [{name}] {i+1}/{n} ({time.time()-t0:.1f}s)", flush=True)

    x_mm.flush()
    y_mm.flush()
    if jrc_mm is not None:
        jrc_mm.flush()
    with open(meta_p, "w", encoding="utf-8") as f:
        json.dump({"n": n, "shape": [10, size, size], "files": names_list}, f, indent=2)
    print(f"[Step 1D] Hoàn tất cache {name}: N={n} kèm Copernicus DEM thực ({time.time()-t0:.1f}s)", flush=True)


def main():
    t_start = time.time()
    print("=== STAGE 1: CHUẨN BỊ DỮ LIỆU SẠCH RÒ RỈ + COPERNICUS GLO-30 DEM ===", flush=True)
    splits_info = step_1a_filter_splits()
    step_1b_download_all_cop30_dem(splits_info)
    step_1c_build_s1s2_dem_pretrain_pool()

    build_hand_split_cache("hand_train", splits_info["hand_train"], is_weak=False)
    build_hand_split_cache("hand_valid", splits_info["hand_valid"], is_weak=False)
    build_hand_split_cache("hand_test", splits_info["hand_test"], is_weak=False)
    build_hand_split_cache("hand_bolivia", splits_info["hand_bolivia"], is_weak=False)
    build_hand_split_cache("weak_clean", splits_info["clean_weak"], is_weak=True)

    print(f"\n=== HOÀN TẤT STAGE 1 TRONG {time.time()-t_start:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()


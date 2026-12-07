"""Stage 3: Fine-tuning and 3-seed evaluation (Sen1Floods11, Bolivia OOD, VGTB LOEO, and ablation)."""

import glob
import json
import os
import random
import sys
import time

import numpy as np
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
from models.racpl import RACPLRadarUNet
from models.unet import PureUNet, build_sar_terrain_physics_features
from stage2_pretrain_models_v2 import HybridBCEDiceLoss, TopoDecStudentUNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = [42, 102, 202]

SEN1_DIR = os.environ.get("SEN1_DIR", os.path.join(REPO_ROOT, "data", "Sen1Floods11_Full"))
CLEAN_V2_DIR = os.path.join(SEN1_DIR, "clean_v2")
PRETRAIN_V2_DIR = os.environ.get("PRETRAIN_V2_DIR", os.path.join(REPO_ROOT, "data", "RACPL_S1S2_V2_DEM"))
CKPT_DIR = os.path.join(PRETRAIN_V2_DIR, "ckpts")
PRETRAIN_SUM = os.path.join(PRETRAIN_V2_DIR, "pretrain_summary_v2.json")

DATA_DIR = os.environ.get("VGTB_DATA_DIR", os.path.join(REPO_ROOT, "data", "vgtb"))
VGTB_V3_DIR = os.path.join(DATA_DIR, "dataset_vgtb_v3")
LBL_DIR = os.path.join(DATA_DIR, "dataset_vgtb", "labels")
DEM_VGTB_PATH = os.path.join(DATA_DIR, "vgtb_dem_srtm_30m.tif")
S2_DRY_PATH = os.path.join(DATA_DIR, "Sentinel2_20230711_MuaKho_QuangMay_ThuBonVuGia.tif")

OUT_JSON = os.environ.get("OUT_JSON", os.path.join(REPO_ROOT, "results", "racpl_ami_v2_leakfree_report.json"))


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_memmap_split(name: str):
    d = os.path.join(CLEAN_V2_DIR, name)
    with open(os.path.join(d, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    n = meta["n"]
    ch, h, w = meta["shape"]
    x_mm = np.memmap(os.path.join(d, "x10_fp16.dat"), dtype=np.float16, mode="r", shape=(n, ch, h, w))
    y_mm = np.memmap(os.path.join(d, "y_i8.dat"), dtype=np.int8, mode="r", shape=(n, 1, h, w))
    jrc_p = os.path.join(d, "jrc_u8.dat")
    jrc_mm = np.memmap(jrc_p, dtype=np.uint8, mode="r", shape=(n, 1, h, w)) if os.path.exists(jrc_p) else None
    return x_mm, y_mm, jrc_mm, meta["files"]


def load_vgtb_eval_scenes():
    """Nạp 3 đợt lũ VGTB đầy đủ kèm DEM, Slope và mặt nạ sông mùa khô 07/2023."""
    with rasterio.open(DEM_VGTB_PATH) as d:
        dem = np.nan_to_num(d.read(1).astype(np.float32), nan=0.0)
    dy, dx = np.gradient(dem, 50.0, 50.0)
    slope = np.degrees(np.arctan(np.sqrt(dx * dx + dy * dy))).astype(np.float32)

    with rasterio.open(S2_DRY_PATH) as s2:
        r = s2.read(1).astype(np.float32)
        g = s2.read(2).astype(np.float32)
        b = s2.read(3).astype(np.float32)
    perm_water = ((r > 0) | (g > 0) | (b > 0)) & (r < 65) & (g < 85) & (b < 95) & (dem < 40.0)

    scenes = {}
    for eid, s_fn, l_fn in [
        ("SK2", "sentinel1_20221015_thu_bon_vu_gia_4_dap.tif", "SK2_label.tif"),
        ("SK3", "sentinel1_20201031_thu_bon_vu_gia_4_dap.tif", "SK3_label.tif"),
        ("SK4", "sentinel1_20231115_thu_bon_vu_gia_4_dap.tif", "SK4_label.tif"),
    ]:
        with rasterio.open(os.path.join(DATA_DIR, s_fn)) as s, rasterio.open(os.path.join(LBL_DIR, l_fn)) as l:
            b0, b1, lbl = s.read(1).astype(np.float32), s.read(2).astype(np.float32), l.read(1)
        valid = (lbl != 255) & ((b0 != 0) | (b1 != 0))
        vv, vh = (b0, b1) if np.median(b0[valid]) >= np.median(b1[valid]) else (b1, b0)
        x10 = build_sar_terrain_physics_features(vv, vh, dem=dem, slope_deg=slope)
        x2 = np.stack([
            np.clip((np.nan_to_num(vv, nan=-18.0) + 25.0) / 20.0, 0, 1),
            np.clip((np.nan_to_num(vh, nan=-24.0) + 35.0) / 30.0, 0, 1),
        ], axis=0).astype(np.float32)
        scenes[eid] = {
            "x10": x10, "x2": x2, "gt": (lbl == 1),
            "valid": valid, "ev_nr": valid & (~perm_water),
            "slope": slope,
        }
    return scenes


def load_all_vgtb_tiles_by_event():
    """Gom toàn bộ 75 ô VGTB 512x512 (25 SK2, 25 SK3, 25 SK4) theo đúng sự kiện lũ cho LOEO."""
    by_event = {"SK2": [], "SK3": [], "SK4": []}
    for sub in ("train", "val", "test"):
        img_paths = sorted(glob.glob(os.path.join(VGTB_V3_DIR, sub, "images", "*.npy")))
        for ip in img_paths:
            bn = os.path.basename(ip)
            ev = bn.split("_")[0]
            lp = os.path.join(VGTB_V3_DIR, sub, "labels", bn)
            if ev in by_event and os.path.exists(lp):
                x = np.load(ip).astype(np.float32)
                y = np.load(lp).astype(np.int8)
                y[y == 255] = -1
                if y.ndim == 2:
                    y = y[np.newaxis, :, :]
                by_event[ev].append((x, y))
    print("[VGTB LOEO Tiles]", {k: len(v) for k, v in by_event.items()}, flush=True)
    return by_event


class CleanCropDataset(Dataset):
    """Dataset linh hoạt ghép HandLabeled (cắt 4 góc 256x256), WeakClean (256x256) và VGTB LOEO (4 góc 256x256)."""
    def __init__(self, hand_x, hand_y, hand_indices, weak_x=None, weak_y=None, weak_indices=None,
                 vgtb_tiles=None, use_2ch=False, hand_repeat=1, terrain_dropout=0.20):
        self.hand_x, self.hand_y = hand_x, hand_y
        self.weak_x, self.weak_y = weak_x, weak_y
        self.vgtb_tiles = vgtb_tiles or []
        self.use_2ch = use_2ch
        self.terrain_dropout = terrain_dropout
        self.samples = []

        # 4 góc 256x256 phủ kín mỗi cảnh 512x512 HandLabeled
        quads = [(0, 0), (0, 256), (256, 0), (256, 256)]
        for _ in range(hand_repeat):
            for idx in hand_indices:
                for qy, qx in quads:
                    self.samples.append(("hand", idx, qy, qx))

        if weak_x is not None and weak_indices is not None:
            for idx in weak_indices:
                self.samples.append(("weak", idx, 0, 0))

        for vi in range(len(self.vgtb_tiles)):
            for qy, qx in quads:
                self.samples.append(("vgtb", vi, qy, qx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        kind, idx, qy, qx = self.samples[i]
        if kind == "hand":
            x10 = np.array(self.hand_x[idx, :, qy:qy + 256, qx:qx + 256], dtype=np.float32)
            yc = np.array(self.hand_y[idx, :, qy:qy + 256, qx:qx + 256], dtype=np.float32)
        elif kind == "weak":
            x10 = np.array(self.weak_x[idx], dtype=np.float32)
            yc = np.array(self.weak_y[idx], dtype=np.float32)
        else:
            xf, yf = self.vgtb_tiles[idx]
            x10 = xf[:, qy:qy + 256, qx:qx + 256].copy()
            yc = yf[:, qy:qy + 256, qx:qx + 256].astype(np.float32).copy()

        x = x10[:2].copy() if self.use_2ch else x10
        k = random.randint(0, 3)
        if k > 0:
            x = np.rot90(x, k, axes=(1, 2)).copy()
            yc = np.rot90(yc, k, axes=(1, 2)).copy()
        if random.random() < 0.5:
            x = np.flip(x, axis=2).copy(); yc = np.flip(yc, axis=2).copy()
        if random.random() < 0.5:
            x = np.flip(x, axis=1).copy(); yc = np.flip(yc, axis=1).copy()
        if (not self.use_2ch) and self.terrain_dropout > 0 and random.random() < self.terrain_dropout:
            x[7], x[8], x[9] = 0.25, 0.0, 0.25
        return torch.from_numpy(x), torch.from_numpy(yc)


def build_model_from_spec(model_key: str):
    if model_key == "unet_pure":
        return PureUNet(in_channels=2, out_channels=1, base_features=32, bilinear=True, task="segmentation").to(DEVICE), True
        # QUAN TRỌNG: task="logits" để PureUNet trả về raw logits (tránh double-sigmoid với BCEWithLogitsLoss)
        return PureUNet(in_channels=2, out_channels=1, base_features=32, bilinear=True, task="logits").to(DEVICE), True
    elif model_key == "cross_modal_kd":
        m = RACPLRadarUNet(10, 1, 32, dropout=0.10).to(DEVICE)
        m.load_state_dict(torch.load(os.path.join(CKPT_DIR, "cross_modal_kd.pt"), map_location=DEVICE, weights_only=True))
        return m, False
    elif model_key == "topodec_kd":
        m = TopoDecStudentUNet(10, 32, dropout=0.10).to(DEVICE)
        m.load_state_dict(torch.load(os.path.join(CKPT_DIR, "topodec_kd.pt"), map_location=DEVICE, weights_only=True))
        return m, False
    elif model_key.startswith("racpl_"):
        mode = model_key.replace("racpl_", "")
        m = RACPLRadarUNet(10, 1, 32, dropout=0.10).to(DEVICE)
        if mode != "no_pretrain":
            m.e_sar.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"racpl_{mode}.pt"), map_location=DEVICE, weights_only=True))
        return m, False
    raise ValueError(model_key)


def predict_split_probs(model, x_mm, use_2ch=False, batch_size=4):
    """Dự đoán bản đồ xác suất (N, 512, 512) cho toàn bộ split 512x512."""
    model.eval()
    n = x_mm.shape[0]
    probs_all = np.zeros((n, 512, 512), dtype=np.float32)
    with torch.no_grad():
        for st in range(0, n, batch_size):
            en = min(st + batch_size, n)
            xb = np.array(x_mm[st:en, :2] if use_2ch else x_mm[st:en], dtype=np.float32)
            t = torch.from_numpy(xb).to(DEVICE)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                p = torch.sigmoid(model(t))[:, 0].float().cpu().numpy()
            probs_all[st:en] = p
    return probs_all


def calc_split_metrics_from_probs(probs, y_mm, jrc_mm, files=None, tau=0.50, filter_prefix=None):
    tp_f = fp_f = fn_f = tp_nr = fp_nr = fn_nr = 0
    for i in range(probs.shape[0]):
        if filter_prefix and (files is None or not files[i].startswith(filter_prefix)):
            continue
        y = np.array(y_mm[i, 0])
        jrc = np.array(jrc_mm[i, 0]) if jrc_mm is not None else np.zeros_like(y)
        valid = (y >= 0)
        ev_nr = valid & (jrc != 1)
        gt = (y == 1)
        pm = probs[i] >= tau

        pf, gf = pm & valid, gt & valid
        tp_f += int((pf & gf).sum()); fp_f += int((pf & ~gf).sum()); fn_f += int((~pf & gf).sum())
        pn, gn = pm & ev_nr, gt & ev_nr
        tp_nr += int((pn & gn).sum()); fp_nr += int((pn & ~gn).sum()); fn_nr += int((~pn & gn).sum())

    def pack(tp, fp, fn):
        return {
            "iou": round(tp / max(tp + fp + fn, 1) * 100.0, 2),
            "f1": round(2 * tp / max(2 * tp + fp + fn, 1) * 100.0, 2),
            "prec": round(tp / max(tp + fp, 1) * 100.0, 2),
            "rec": round(tp / max(tp + fn, 1) * 100.0, 2),
            "tp": tp, "fp": fp, "fn": fn,
        }
    return {"full": pack(tp_f, fp_f, fn_f), "non_river": pack(tp_nr, fp_nr, fn_nr)}


def evaluate_val_loss_and_iou(model, val_x, val_y, val_jrc, use_2ch=False):
    model.eval()
    crit = HybridBCEDiceLoss()
    val_loss_sum = 0.0
    n = val_x.shape[0]
    probs = np.zeros((n, 512, 512), dtype=np.float32)
    with torch.no_grad():
        for st in range(0, n, 4):
            en = min(st + 4, n)
            xb = np.array(val_x[st:en, :2] if use_2ch else val_x[st:en], dtype=np.float32)
            yb = np.array(val_y[st:en], dtype=np.float32)
            xt, yt = torch.from_numpy(xb).to(DEVICE), torch.from_numpy(yb).to(DEVICE)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                logits = model(xt)
                l = crit(logits, yt)
                p = torch.sigmoid(logits)[:, 0].float().cpu().numpy()
            val_loss_sum += float(l.item()) * (en - st)
            probs[st:en] = p
    m = calc_split_metrics_from_probs(probs, val_y, val_jrc, tau=0.50)
    return round(val_loss_sum / n, 5), m["full"]["iou"], m["non_river"]["iou"], probs


def find_best_tau_on_val(val_probs, val_y, val_jrc):
    best_tau, best_nr = 0.50, -1.0
    for tau in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
        m = calc_split_metrics_from_probs(val_probs, val_y, val_jrc, tau=tau)
        if m["non_river"]["iou"] > best_nr:
            best_nr = m["non_river"]["iou"]
            best_tau = tau
    return best_tau, best_nr


def eval_vgtb_scene(model, scene, use_2ch=False, tau=0.50):
    """Đánh giá 1 cảnh VGTB đầy đủ (cả RAW không lọc độ dốc và có lọc Slope <= 7 độ)."""
    model.eval()
    feats = scene["x2"] if use_2ch else scene["x10"]
    _, h, w = feats.shape
    acc = np.zeros((h, w), dtype=np.float32)
    wgt = np.zeros((h, w), dtype=np.float32)
    with torch.no_grad():
        for y0 in range(0, h, 448):
            y1 = min(y0 + 512, h); ys = max(0, y1 - 512)
            for x0 in range(0, w, 448):
                x1 = min(x0 + 512, w); xs = max(0, x1 - 512)
                t = torch.from_numpy(feats[:, ys:y1, xs:x1]).unsqueeze(0).to(DEVICE)
                with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                    p = torch.sigmoid(model(t))[0, 0].float().cpu().numpy()
                acc[ys:y1, xs:x1] += p; wgt[ys:y1, xs:x1] += 1.0
    prob = acc / np.maximum(wgt, 1.0)

    def calc(pm, ev):
        p = pm & ev; g = scene["gt"] & ev
        tp = int((p & g).sum()); fp = int((p & ~g).sum()); fn = int((~p & g).sum())
        return {
            "iou": round(tp / max(tp + fp + fn, 1) * 100.0, 2),
            "f1": round(2 * tp / max(2 * tp + fp + fn, 1) * 100.0, 2),
            "prec": round(tp / max(tp + fp, 1) * 100.0, 2),
            "rec": round(tp / max(tp + fn, 1) * 100.0, 2),
            "tp": tp, "fp": fp, "fn": fn,
        }

    pm_raw = prob >= tau
    pm_slp = pm_raw & (scene["slope"] <= 7.0)
    return {
        "raw": {"full": calc(pm_raw, scene["valid"]), "non_river": calc(pm_raw, scene["ev_nr"])},
        "slope7": {"full": calc(pm_slp, scene["valid"]), "non_river": calc(pm_slp, scene["ev_nr"])},
    }


def train_with_val_tracking(model, use_2ch, train_ds, val_x, val_y, val_jrc,
                            epochs=25, lr=3e-4, encoder_policy="full",
                            eval_every=1, seed=42):
    """
    Huấn luyện với theo dõi 89 cảnh Validation sau mỗi eval_every epoch:
      - encoder_policy: 'full' (cập nhật toàn mạng cùng lr), 'diff_lr' (đóng băng encoder 3ep + lr*0.25),
        'frozen' (đóng băng hoàn toàn encoder, chỉ huấn luyện decoder).
      - Trả về best_state_dict (theo Val NR IoU), last_state_dict, history, best_epoch, best_tau, elapsed_sec.
    """
    set_seed(seed)
    t0 = time.time()
    loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=0)
    accum = 2
    crit = HybridBCEDiceLoss()
    enc_mod = getattr(model, "e_sar", None) or getattr(model, "encoder", None)

    if encoder_policy == "frozen" and enc_mod is not None:
        for p in enc_mod.parameters():
            p.requires_grad = False
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    elif encoder_policy == "diff_lr" and enc_mod is not None:
        enc_ids = set(id(p) for p in enc_mod.parameters())
        dec_params = [p for p in model.parameters() if id(p) not in enc_ids]
        opt = torch.optim.AdamW([
            {"params": list(enc_mod.parameters()), "lr": lr * 0.25},
            {"params": dec_params, "lr": lr},
        ], weight_decay=1e-4)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    history = []
    best_val_nr = -1.0
    best_epoch = epochs
    best_sd = None
    best_val_probs = None

    for ep in range(1, epochs + 1):
        if encoder_policy == "diff_lr" and enc_mod is not None:
            req = (ep > 3)
            for p in enc_mod.parameters():
                p.requires_grad = req

        model.train()
        opt.zero_grad(set_to_none=True)
        tr_loss_sum = 0.0
        n_batches = 0
        for bi, (x, y) in enumerate(loader, 1):
            x, y = x.to(DEVICE), y.to(DEVICE)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                loss = crit(model(x), y) / accum
            scaler.scale(loss).backward()
            tr_loss_sum += float(loss.item()) * accum
            n_batches += 1
            if bi % accum == 0 or bi == len(loader):
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        sch.step()
        tr_loss = round(tr_loss_sum / max(n_batches, 1), 5)

        if ep % eval_every == 0 or ep == epochs:
            vl, vf, vnr, vprobs = evaluate_val_loss_and_iou(model, val_x, val_y, val_jrc, use_2ch=use_2ch)
            history.append({"ep": ep, "train_loss": tr_loss, "val_loss": vl, "val_full": vf, "val_nr": vnr})
            if vnr > best_val_nr:
                best_val_nr = vnr
                best_epoch = ep
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_val_probs = vprobs

    last_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_tau, best_val_nr_tau = find_best_tau_on_val(best_val_probs, val_y, val_jrc)
    elapsed = round(time.time() - t0, 2)
    return {
        "best_sd": best_sd, "last_sd": last_sd,
        "best_epoch": best_epoch, "best_val_nr_05": best_val_nr,
        "best_tau": best_tau, "best_val_nr_tau": best_val_nr_tau,
        "history": history, "sec": elapsed,
    }


def eval_full_suite(model, use_2ch, tau, test_x, test_y, test_jrc, test_files,
                    bol_x, bol_y, bol_jrc, vgtb_scenes=None):
    tp = predict_split_probs(model, test_x, use_2ch=use_2ch)
    bp = predict_split_probs(model, bol_x, use_2ch=use_2ch)
    out = {
        "sen1_90_tau": calc_split_metrics_from_probs(tp, test_y, test_jrc, tau=tau),
        "sen1_90_05": calc_split_metrics_from_probs(tp, test_y, test_jrc, tau=0.50),
        "mekong_tau": calc_split_metrics_from_probs(tp, test_y, test_jrc, files=test_files, tau=tau, filter_prefix="Mekong_"),
        "mekong_05": calc_split_metrics_from_probs(tp, test_y, test_jrc, files=test_files, tau=0.50, filter_prefix="Mekong_"),
        "bolivia_tau": calc_split_metrics_from_probs(bp, bol_y, bol_jrc, tau=tau),
        "bolivia_05": calc_split_metrics_from_probs(bp, bol_y, bol_jrc, tau=0.50),
    }
    if vgtb_scenes is not None:
        v_res = {}
        for eid, sc in vgtb_scenes.items():
            v_res[eid] = eval_vgtb_scene(model, sc, use_2ch=use_2ch, tau=tau)
        out["vgtb_zeroshot_raw_nr"] = round(float(np.mean([v_res[e]["raw"]["non_river"]["iou"] for e in v_res])), 2)
        out["vgtb_zeroshot_slp7_nr"] = round(float(np.mean([v_res[e]["slope7"]["non_river"]["iou"] for e in v_res])), 2)
        out["vgtb_zeroshot_events"] = v_res
    return out


def agg_mean_std(vals):
    a = np.array(vals, dtype=np.float64)
    return {"mean": round(float(a.mean()), 2), "std": round(float(a.std(ddof=0)), 2)}


def main():
    t_all = time.time()
    hand_tr_x, hand_tr_y, _, hand_tr_files = load_memmap_split("hand_train")
    val_x, val_y, val_jrc, _ = load_memmap_split("hand_valid")
    test_x, test_y, test_jrc, test_files = load_memmap_split("hand_test")
    bol_x, bol_y, bol_jrc, _ = load_memmap_split("hand_bolivia")
    weak_x, weak_y, _, weak_files = load_memmap_split("weak_clean")

    # Nạp sẵn các tập nhỏ (tổng ~2,3 GB FP16) vào RAM để tăng tốc ~2x khi huấn luyện/validation
    hand_tr_x = np.array(hand_tr_x)
    hand_tr_y = np.array(hand_tr_y)
    val_x = np.array(val_x)
    val_y = np.array(val_y)
    val_jrc = np.array(val_jrc)
    test_x = np.array(test_x)
    test_y = np.array(test_y)
    test_jrc = np.array(test_jrc)
    bol_x = np.array(bol_x)
    bol_y = np.array(bol_y)
    bol_jrc = np.array(bol_jrc)

    vgtb_scenes = load_vgtb_eval_scenes()
    vgtb_tiles_ev = load_all_vgtb_tiles_by_event()

    with open(os.path.join(CLEAN_V2_DIR, "clean_splits_v2.json"), "r", encoding="utf-8") as f:
        split_audit = json.load(f)
    with open(PRETRAIN_SUM, "r", encoding="utf-8") as f:
        pre_sum = json.load(f)

    report = {}
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON, "r", encoding="utf-8") as f:
            report = json.load(f)

    report["hardware"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    report["seeds"] = SEEDS
    report["data_audit"] = {
        "hand_train": len(hand_tr_files),
        "hand_valid": val_x.shape[0],
        "hand_test": test_x.shape[0],
        "hand_bolivia_ood": bol_x.shape[0],
        "weak_raw": split_audit["weak_raw_total"],
        "weak_overlap_test": split_audit["overlap_test"],
        "weak_overlap_valid": split_audit["overlap_valid"],
        "weak_overlap_bolivia": split_audit["overlap_bolivia"],
        "weak_removed_total": split_audit["removed_total"],
        "weak_clean_remaining": len(weak_files),
        "vgtb_loeo_tiles_per_event": {k: len(v) for k, v in vgtb_tiles_ev.items()},
    }
    report["pretrain_summary"] = pre_sum

    def save_rep():
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    all_hand_idx = list(range(len(hand_tr_files)))
    all_weak_idx = list(range(len(weak_files)))
    main_models = ["unet_pure", "cross_modal_kd", "topodec_kd", "racpl_full"]

    # =========================================================================
    # SUB-EXP 3.0: CHỌN CHUNG 1 LEARNING RATE TRÊN 89 CẢNH VALIDATION
    # =========================================================================
    lr_cal = report.get("lr_calibration", {})
    need_lr_cal = ("selected_shared_lr" not in lr_cal) or any(
        lr_cal.get("grid", {}).get(f"{lr:.0e}", {}).get("unet_pure", {}).get("best_val_nr", 0) < 20.0
        for lr in [1e-4, 2e-4, 3e-4]
    )
    if need_lr_cal:
        print("\n=== SUB-EXP 3.0: CHỌN CHUNG 1 LEARNING RATE TRÊN 89 CẢNH VALIDATION ===", flush=True)
        lr_grid = [1e-4, 2e-4, 3e-4]
        lr_res = lr_cal.get("grid", {})
        for lr in lr_grid:
            lr_key = f"{lr:.0e}"
            lr_res.setdefault(lr_key, {})
            scores = []
            for mk in main_models:
                if mk in lr_res[lr_key] and not (mk == "unet_pure" and lr_res[lr_key][mk].get("best_val_nr", 0) < 20.0):
                    scores.append(lr_res[lr_key][mk]["best_val_nr"])
                    continue
                m, u2 = build_model_from_spec(mk)
                ds = CleanCropDataset(hand_tr_x, hand_tr_y, all_hand_idx, use_2ch=u2, terrain_dropout=0.20)
                tr = train_with_val_tracking(m, u2, ds, val_x, val_y, val_jrc, epochs=15, lr=lr, encoder_policy="full", eval_every=3, seed=42)
                lr_res[lr_key][mk] = {"best_val_nr": tr["best_val_nr_05"], "best_epoch": tr["best_epoch"]}
                scores.append(tr["best_val_nr_05"])
                del m; torch.cuda.empty_cache()
            lr_res[lr_key]["mean_val_nr"] = round(float(np.mean(scores)), 2)
            print(f"  LR={lr_key}: mean Val NR={lr_res[lr_key]['mean_val_nr']}% | {lr_res[lr_key]}", flush=True)

        best_lr_key = max(lr_res.keys(), key=lambda k: lr_res[k]["mean_val_nr"])
        shared_lr = float(best_lr_key)
        report["lr_calibration"] = {"grid": lr_res, "selected_shared_lr": shared_lr}
        save_rep()
        print(f"==> CHỌN CHUNG SHARED_LR = {shared_lr} (Val NR trung bình cao nhất)", flush=True)
    else:
        shared_lr = report["lr_calibration"]["selected_shared_lr"]
        print(f"[Skip 3.0] Dùng SHARED_LR = {shared_lr}", flush=True)

    # =========================================================================
    # SUB-EXP 3.1: ĐÓNG BĂNG E_SAR vs DIFFERENTIAL-LR vs FULL-LR (3 SEEDS)
    # =========================================================================
    if "encoder_policy_study" not in report:
        print("\n=== SUB-EXP 3.1: ĐỐI CHIẾU FROZEN E_SAR vs DIFF-LR vs FULL-LR (3 SEEDS, 100% HAND) ===", flush=True)
        pol_res = {}
        for pol in ["frozen", "diff_lr", "full"]:
            runs = []
            for sd in SEEDS:
                m, u2 = build_model_from_spec("racpl_full")
                ds = CleanCropDataset(hand_tr_x, hand_tr_y, all_hand_idx, use_2ch=False, terrain_dropout=0.20)
                tr = train_with_val_tracking(m, False, ds, val_x, val_y, val_jrc, epochs=22, lr=shared_lr, encoder_policy=pol, eval_every=2, seed=sd)
                tr = train_with_val_tracking(m, False, ds, val_x, val_y, val_jrc, epochs=20, lr=shared_lr, encoder_policy=pol, eval_every=2, seed=sd)
                m.load_state_dict(tr["best_sd"])
                ev = eval_full_suite(m, False, tr["best_tau"], test_x, test_y, test_jrc, test_files, bol_x, bol_y, bol_jrc)
                runs.append({
                    "seed": sd, "best_epoch": tr["best_epoch"], "best_tau": tr["best_tau"],
                    "val_nr_05": tr["best_val_nr_05"], "val_nr_tau": tr["best_val_nr_tau"],
                    "sen1_full": ev["sen1_90_tau"]["full"]["iou"],
                    "sen1_nr": ev["sen1_90_tau"]["non_river"]["iou"],
                    "bol_full": ev["bolivia_tau"]["full"]["iou"],
                    "bol_nr": ev["bolivia_tau"]["non_river"]["iou"],
                })
                del m; torch.cuda.empty_cache()
            pol_res[pol] = {
                "per_seed": runs,
                "summary": {
                    k: agg_mean_std([r[k] for r in runs])
                    for k in ("val_nr_tau", "sen1_full", "sen1_nr", "bol_full", "bol_nr")
                }
            }
            print(f"  [Policy={pol:7s}] {pol_res[pol]['summary']}", flush=True)
        report["encoder_policy_study"] = pol_res
        save_rep()
    else:
        print("[Skip 3.1] Đã có encoder_policy_study", flush=True)

    # Chọn policy tốt nhất (hoặc diff_lr/full) từ 3.1 cho RA-CPL ở các mục sau — giữ thống nhất và ghi rõ
    best_racpl_pol = max(
        ["diff_lr", "full"],
        key=lambda p: report["encoder_policy_study"][p]["summary"]["val_nr_tau"]["mean"],
    )
    report["selected_racpl_encoder_policy"] = best_racpl_pol
    print(f"[Encoder Policy cho RA-CPL] {best_racpl_pol}", flush=True)

    # =========================================================================
    # SUB-EXP 3.2: BENCHMARK 4 MÔ HÌNH QUA 4 MỨC NHÃN RÕ RÀNG (3 SEEDS)
    # =========================================================================
    report.setdefault("main_benchmark_3seed", {})
    regimes = [
        ("10pct_hand", 25, False, 25, 1),
        ("25pct_hand", 63, False, 25, 1),
        ("100pct_hand", 252, False, 25, 1),
        ("100pct_hand_plus_weak", 252, True, 12, 2),
        ("100pct_hand", 252, False, 22, 2),
        ("100pct_hand_plus_weak", 252, True, 10, 2),
    ]
    for reg_name, n_hand, use_weak, eps, ev_every in regimes:
        if reg_name in report["main_benchmark_3seed"] and len(report["main_benchmark_3seed"][reg_name]) == len(main_models):
            print(f"[Skip 3.2] Đã có {reg_name}", flush=True)
            continue
        print(f"\n=== SUB-EXP 3.2 [{reg_name}]: n_hand={n_hand}, use_weak={use_weak} ({len(all_weak_idx) if use_weak else 0}), epochs={eps} ===", flush=True)
        report["main_benchmark_3seed"].setdefault(reg_name, {})

        for mk in main_models:
            if mk in report["main_benchmark_3seed"][reg_name]:
                continue
            pol = best_racpl_pol if mk == "racpl_full" else "full"
            runs = []
            for sd in SEEDS:
                rng = random.Random(sd)
                h_idx = rng.sample(all_hand_idx, n_hand) if n_hand < len(all_hand_idx) else list(all_hand_idx)
                w_idx = all_weak_idx if use_weak else None
                m, u2 = build_model_from_spec(mk)
                ds = CleanCropDataset(
                    hand_tr_x, hand_tr_y, h_idx,
                    weak_x=weak_x if use_weak else None, weak_y=weak_y if use_weak else None, weak_indices=w_idx,
                    use_2ch=u2, hand_repeat=1, terrain_dropout=0.20,
                )
                tr = train_with_val_tracking(m, u2, ds, val_x, val_y, val_jrc, epochs=eps, lr=shared_lr,
                                             encoder_policy=pol, eval_every=ev_every, seed=sd)

                # Đánh giá best-val checkpoint
                m.load_state_dict(tr["best_sd"])
                ev_best = eval_full_suite(
                    m, u2, tr["best_tau"], test_x, test_y, test_jrc, test_files,
                    bol_x, bol_y, bol_jrc,
                    vgtb_scenes=vgtb_scenes if reg_name in ("100pct_hand", "100pct_hand_plus_weak") else None,
                )
                # Evaluate last-epoch checkpoint at fixed threshold tau=0.50
                m.load_state_dict(tr["last_sd"])
                ev_last_tp = predict_split_probs(m, test_x, use_2ch=u2)
                ev_last_sen1 = calc_split_metrics_from_probs(ev_last_tp, test_y, test_jrc, tau=0.50)

                run_item = {
                    "seed": sd,
                    "n_hand_unique": n_hand,
                    "n_weak_unique": len(all_weak_idx) if use_weak else 0,
                    "finetune_sec": tr["sec"],
                    "best_epoch": tr["best_epoch"],
                    "best_tau": tr["best_tau"],
                    "val_nr_05": tr["best_val_nr_05"],
                    "val_nr_tau": tr["best_val_nr_tau"],
                    "best_ckpt": ev_best,
                    "last_ckpt_sen1_05": ev_last_sen1,
                }
                if sd == 42:
                    run_item["history"] = tr["history"]
                runs.append(run_item)
                print(
                    f"  [{reg_name:21s} | {mk:14s} | s={sd}] ep*={tr['best_epoch']:2d} tau*={tr['best_tau']:.2f} "
                    f"| Sen1 NR={ev_best['sen1_90_tau']['non_river']['iou']:.2f}% (last05={ev_last_sen1['non_river']['iou']:.2f}%) "
                    f"| Bol NR={ev_best['bolivia_tau']['non_river']['iou']:.2f}% | Mek NR={ev_best['mekong_tau']['non_river']['iou']:.2f}%",
                    flush=True,
                )
                del m; torch.cuda.empty_cache()

            summary = {
                "finetune_sec": agg_mean_std([r["finetune_sec"] for r in runs]),
                "val_nr_tau": agg_mean_std([r["val_nr_tau"] for r in runs]),
                "sen1_full_tau": agg_mean_std([r["best_ckpt"]["sen1_90_tau"]["full"]["iou"] for r in runs]),
                "sen1_nr_tau": agg_mean_std([r["best_ckpt"]["sen1_90_tau"]["non_river"]["iou"] for r in runs]),
                "sen1_nr_prec_tau": agg_mean_std([r["best_ckpt"]["sen1_90_tau"]["non_river"]["prec"] for r in runs]),
                "sen1_nr_05": agg_mean_std([r["best_ckpt"]["sen1_90_05"]["non_river"]["iou"] for r in runs]),
                "sen1_nr_last05": agg_mean_std([r["last_ckpt_sen1_05"]["non_river"]["iou"] for r in runs]),
                "mekong_nr_tau": agg_mean_std([r["best_ckpt"]["mekong_tau"]["non_river"]["iou"] for r in runs]),
                "bolivia_full_tau": agg_mean_std([r["best_ckpt"]["bolivia_tau"]["full"]["iou"] for r in runs]),
                "bolivia_nr_tau": agg_mean_std([r["best_ckpt"]["bolivia_tau"]["non_river"]["iou"] for r in runs]),
                "bolivia_nr_05": agg_mean_std([r["best_ckpt"]["bolivia_05"]["non_river"]["iou"] for r in runs]),
            }
            if reg_name in ("100pct_hand", "100pct_hand_plus_weak"):
                summary["vgtb_zs_raw_nr"] = agg_mean_std([r["best_ckpt"]["vgtb_zeroshot_raw_nr"] for r in runs])
                summary["vgtb_zs_slp7_nr"] = agg_mean_std([r["best_ckpt"]["vgtb_zeroshot_slp7_nr"] for r in runs])

            report["main_benchmark_3seed"][reg_name][mk] = {"per_seed": runs, "summary": summary}
            save_rep()

    # =========================================================================
    # SUB-EXP 3.3: VGTB LEAVE-ONE-EVENT-OUT (LOEO) 3-FOLD CV (0% LEAKAGE, 3 SEEDS)
    # =========================================================================
    report.setdefault("vgtb_loeo_3fold_3seed", {})
    if len(report["vgtb_loeo_3fold_3seed"]) < len(main_models):
        print("\n=== SUB-EXP 3.3: VGTB LEAVE-ONE-EVENT-OUT (LOEO) 3-FOLD CV (0% RÒ RỈ, 3 SEEDS) ===", flush=True)
        events = ["SK2", "SK3", "SK4"]
        for mk in main_models:
            if mk in report["vgtb_loeo_3fold_3seed"]:
                continue
            pol = best_racpl_pol if mk == "racpl_full" else "full"
            per_fold = {}
            for hold_ev in events:
                train_evs = [e for e in events if e != hold_ev]
                v_tiles = vgtb_tiles_ev[train_evs[0]] + vgtb_tiles_ev[train_evs[1]]
                fold_runs = []
                for sd in SEEDS:
                    m, u2 = build_model_from_spec(mk)
                    ds = CleanCropDataset(hand_tr_x, hand_tr_y, all_hand_idx, vgtb_tiles=v_tiles,
                                          use_2ch=u2, hand_repeat=1, terrain_dropout=0.20)
                    tr = train_with_val_tracking(m, u2, ds, val_x, val_y, val_jrc, epochs=20, lr=shared_lr,
                                                 encoder_policy=pol, eval_every=2, seed=sd)
                    tr = train_with_val_tracking(m, u2, ds, val_x, val_y, val_jrc, epochs=18, lr=shared_lr,
                                                 encoder_policy=pol, eval_every=3, seed=sd)
                    m.load_state_dict(tr["best_sd"])
                    ev_res = eval_vgtb_scene(m, vgtb_scenes[hold_ev], use_2ch=u2, tau=tr["best_tau"])
                    fold_runs.append({
                        "seed": sd, "best_epoch": tr["best_epoch"], "best_tau": tr["best_tau"],
                        "raw_full": ev_res["raw"]["full"]["iou"],
                        "raw_nr": ev_res["raw"]["non_river"]["iou"],
                        "slope7_full": ev_res["slope7"]["full"]["iou"],
                        "slope7_nr": ev_res["slope7"]["non_river"]["iou"],
                        "detail": ev_res,
                    })
                    del m; torch.cuda.empty_cache()

                per_fold[hold_ev] = {
                    "train_events": train_evs,
                    "n_vgtb_train_tiles": len(v_tiles),
                    "per_seed": fold_runs,
                    "summary": {
                        k: agg_mean_std([r[k] for r in fold_runs])
                        for k in ("raw_full", "raw_nr", "slope7_full", "slope7_nr")
                    },
                }
                print(
                    f"  [LOEO {mk:14s} | Hold={hold_ev}] RAW NR={per_fold[hold_ev]['summary']['raw_nr']['mean']:.2f}±{per_fold[hold_ev]['summary']['raw_nr']['std']:.2f}% "
                    f"| Slope7 NR={per_fold[hold_ev]['summary']['slope7_nr']['mean']:.2f}±{per_fold[hold_ev]['summary']['slope7_nr']['std']:.2f}%",
                    flush=True,
                )

            # Trung bình LOEO qua cả 3 sự kiện cho từng seed -> mean ± std chuẩn
            avg_raw_nr_seeds = [float(np.mean([per_fold[e]["per_seed"][si]["raw_nr"] for e in events])) for si in range(len(SEEDS))]
            avg_slp_nr_seeds = [float(np.mean([per_fold[e]["per_seed"][si]["slope7_nr"] for e in events])) for si in range(len(SEEDS))]
            avg_raw_f_seeds = [float(np.mean([per_fold[e]["per_seed"][si]["raw_full"] for e in events])) for si in range(len(SEEDS))]
            avg_slp_f_seeds = [float(np.mean([per_fold[e]["per_seed"][si]["slope7_full"] for e in events])) for si in range(len(SEEDS))]

            report["vgtb_loeo_3fold_3seed"][mk] = {
                "per_fold": per_fold,
                "loeo_overall": {
                    "raw_full": agg_mean_std(avg_raw_f_seeds),
                    "raw_nr": agg_mean_std(avg_raw_nr_seeds),
                    "slope7_full": agg_mean_std(avg_slp_f_seeds),
                    "slope7_nr": agg_mean_std(avg_slp_nr_seeds),
                },
            }
            print(f"==> LOEO OVERALL [{mk}]: {report['vgtb_loeo_3fold_3seed'][mk]['loeo_overall']}", flush=True)
            save_rep()
    else:
        print("[Skip 3.3] Đã có vgtb_loeo_3fold_3seed", flush=True)

    # =========================================================================
    # SUB-EXP 3.4: ABLATION 5 NHÁNH CỐ ĐỊNH 5.000 BƯỚC (10% & 25% HAND, 3 SEEDS)
    # =========================================================================
    report.setdefault("ablation_5branch_fixed_steps", {})
    ab_models = ["racpl_full", "racpl_no_wtime", "racpl_no_wcloud", "racpl_unweighted", "racpl_no_pretrain"]
    for reg_name, n_hand in [("10pct_hand", 25), ("25pct_hand", 63)]:
        report["ablation_5branch_fixed_steps"].setdefault(reg_name, {})
        if len(report["ablation_5branch_fixed_steps"][reg_name]) == len(ab_models):
            print(f"[Skip 3.4] Đã có ablation {reg_name}", flush=True)
            continue
        print(f"\n=== SUB-EXP 3.4: ABLATION 5 NHÁNH ({reg_name}, n_hand={n_hand}, 5.000 steps cố định, 3 SEEDS) ===", flush=True)
        for mk in ab_models:
            if mk in report["ablation_5branch_fixed_steps"][reg_name]:
                continue
            pol = "full" if mk == "racpl_no_pretrain" else best_racpl_pol
            runs = []
            for sd in SEEDS:
                rng = random.Random(sd)
                h_idx = rng.sample(all_hand_idx, n_hand)
                m, _ = build_model_from_spec(mk)
                ds = CleanCropDataset(hand_tr_x, hand_tr_y, h_idx, use_2ch=False, terrain_dropout=0.20)
                tr = train_with_val_tracking(m, False, ds, val_x, val_y, val_jrc, epochs=25, lr=shared_lr,
                                             encoder_policy=pol, eval_every=1, seed=sd)
                tr = train_with_val_tracking(m, False, ds, val_x, val_y, val_jrc, epochs=22, lr=shared_lr,
                                             encoder_policy=pol, eval_every=2, seed=sd)
                m.load_state_dict(tr["best_sd"])
                ev = eval_full_suite(m, False, tr["best_tau"], test_x, test_y, test_jrc, test_files,
                                     bol_x, bol_y, bol_jrc, vgtb_scenes=vgtb_scenes)
                runs.append({
                    "seed": sd, "best_epoch": tr["best_epoch"], "best_tau": tr["best_tau"],
                    "val_nr_tau": tr["best_val_nr_tau"],
                    "sen1_full": ev["sen1_90_tau"]["full"]["iou"],
                    "sen1_nr": ev["sen1_90_tau"]["non_river"]["iou"],
                    "mekong_nr": ev["mekong_tau"]["non_river"]["iou"],
                    "bolivia_full": ev["bolivia_tau"]["full"]["iou"],
                    "bolivia_nr": ev["bolivia_tau"]["non_river"]["iou"],
                    "vgtb_zs_raw_nr": ev["vgtb_zeroshot_raw_nr"],
                    "vgtb_zs_slp7_nr": ev["vgtb_zeroshot_slp7_nr"],
                })
                del m; torch.cuda.empty_cache()

            summary = {
                k: agg_mean_std([r[k] for r in runs])
                for k in ("val_nr_tau", "sen1_full", "sen1_nr", "mekong_nr", "bolivia_full", "bolivia_nr", "vgtb_zs_raw_nr", "vgtb_zs_slp7_nr")
            }
            report["ablation_5branch_fixed_steps"][reg_name][mk] = {
                "pretrain_steps": 0 if mk == "racpl_no_pretrain" else pre_sum["total_steps"],
                "pretrain_n_pairs": 0 if mk == "racpl_no_pretrain" else pre_sum["pool_stats"]["n_pairs"],
                "per_seed": runs,
                "summary": summary,
            }
            print(
                f"  [Abl {reg_name} | {mk:17s}] Sen1 NR={summary['sen1_nr']['mean']:.2f}±{summary['sen1_nr']['std']:.2f}% "
                f"| Bol NR={summary['bolivia_nr']['mean']:.2f}±{summary['bolivia_nr']['std']:.2f}% "
                f"| VGTB-ZS NR={summary['vgtb_zs_slp7_nr']['mean']:.2f}±{summary['vgtb_zs_slp7_nr']['std']:.2f}%",
                flush=True,
            )
            save_rep()

    report["stage3_wall_sec"] = round(time.time() - t_all, 2)
    save_rep()
    print(f"\n=== HOÀN TẤT TOÀN BỘ STAGE 3 TRONG {report['stage3_wall_sec']}s -> {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()

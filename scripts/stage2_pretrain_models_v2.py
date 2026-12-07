"""Stage 2: Fixed-step pretraining (Cross-Modal KD, TopoDec-KD, and RA-CPL variants)."""

import argparse
import csv
import glob
import json
import math
import os
import random
import sys
import time

import numpy as np
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
from models.racpl import CrossModalPredictor, RACPLRadarUNet, RadarEncoder, apply_patch_masking
from models.unet import OutConv, ResDoubleConv, ResUp

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42

PRETRAIN_V2_DIR = os.environ.get("PRETRAIN_V2_DIR", os.path.join(REPO_ROOT, "data", "RACPL_S1S2_V2_DEM"))
CHUNKS_V2_DIR = os.path.join(PRETRAIN_V2_DIR, "chunks")
CACHE_DIR = os.path.join(PRETRAIN_V2_DIR, "teacher_cache")
CKPT_DIR = os.path.join(PRETRAIN_V2_DIR, "ckpts")
SEN1_DIR = os.environ.get("SEN1_DIR", os.path.join(REPO_ROOT, "data", "Sen1Floods11_Full"))
SUMMARY_JSON = os.path.join(PRETRAIN_V2_DIR, "pretrain_summary_v2.json")

os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

TOTAL_STEPS = 5000  # Cố định số bước cập nhật optimizer giống nhau cho mọi nhánh (eff_bs=16 => 80.000 lượt mẫu)
MICRO_BATCH = 8
ACCUM = 2


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_s2_6bands(raw_6chw: np.ndarray) -> np.ndarray:
    out = np.zeros_like(raw_6chw, dtype=np.float32)
    for bi in range(6):
        b = np.nan_to_num(raw_6chw[bi].astype(np.float32), nan=0.0)
        pos = b[b > 0]
        off = 1000.0 if (len(pos) > 0 and float(np.median(pos)) >= 1200.0) else 0.0
        out[bi] = np.clip((b - off) / 10000.0, 0.0, 1.0)
    return out


def build_sar10_with_terrain_gpu(sar2_bchw: torch.Tensor, terr3_bchw: torch.Tensor) -> torch.Tensor:
    vv = torch.clamp(torch.nan_to_num(sar2_bchw[:, 0], nan=-18.0), -30.0, -5.0)
    vh = torch.clamp(torch.nan_to_num(sar2_bchw[:, 1], nan=-24.0), -35.0, -5.0)

    vv_norm = torch.clamp((vv + 25.0) / 20.0, 0.0, 1.0)
    vh_norm = torch.clamp((vh + 35.0) / 30.0, 0.0, 1.0)
    pol_diff = torch.clamp((vv - vh) / 15.0, 0.0, 1.0)
    joint_w = torch.clamp((-(vv + vh) - 20.0) / 35.0, 0.0, 1.0)

    v_unsq = vv_norm.unsqueeze(1)
    m_vv = F.avg_pool2d(v_unsq, kernel_size=5, stride=1, padding=2)
    sq_vv = F.avg_pool2d(v_unsq * v_unsq, kernel_size=5, stride=1, padding=2)
    lstd = torch.clamp(torch.sqrt(torch.clamp(sq_vv - m_vv * m_vv, min=0.0)) / 0.25, 0.0, 1.0).squeeze(1)

    vv_lin = torch.pow(10.0, torch.clamp(vv, -35.0, 5.0) / 10.0)
    vh_lin = torch.pow(10.0, torch.clamp(vh, -40.0, 5.0) / 10.0)
    rvi_norm = torch.clamp(((4.0 * vh_lin) / (vv_lin + vh_lin + 1e-6)) / 1.5, 0.0, 1.0)

    vv_smooth = F.avg_pool2d(v_unsq, kernel_size=7, stride=1, padding=3).squeeze(1)
    dbl = torch.clamp((vv_norm - vv_smooth) * 3.0 + 0.5 * pol_diff, 0.0, 1.0)

    sar7 = torch.stack([vv_norm, vh_norm, pol_diff, joint_w, lstd, rvi_norm, dbl], dim=1)
    terr3 = torch.clamp(torch.nan_to_num(terr3_bchw, nan=0.0), 0.0, 1.0)
    return torch.cat([sar7, terr3], dim=1)


class HybridBCEDiceLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits, targets):
        val = (targets >= 0).float()
        clean = torch.clamp(targets, 0.0, 1.0)
        b = (self.bce(logits, clean) * val).sum() / (val.sum() + 1e-8)
        p = torch.sigmoid(logits) * val
        c = clean * val
        d = (2.0 * (p * c).sum() + 1.0) / (p.sum() + c.sum() + 1.0)
        return 0.45 * b + 0.55 * (1.0 - d)


class OpticalTeacherUNet(nn.Module):
    def __init__(self, in_ch=6, base=32):
        super().__init__()
        f = base
        self.inc = ResDoubleConv(in_ch, f)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), ResDoubleConv(f, f * 2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), ResDoubleConv(f * 2, f * 4))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), ResDoubleConv(f * 4, f * 8))
        self.down4 = nn.Sequential(nn.MaxPool2d(2), ResDoubleConv(f * 8, f * 8))
        self.up1 = ResUp(f * 16, f * 4)
        self.up2 = ResUp(f * 8, f * 2)
        self.up3 = ResUp(f * 4, f)
        self.up4 = ResUp(f * 2, f)
        self.outc = OutConv(f, 1)

    def forward_features(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        u = self.up1(x5, x4)
        u = self.up2(u, x3)
        u = self.up3(u, x2)
        u = self.up4(u, x1)
        return self.outc(u), x5, u

    def forward(self, x):
        return self.forward_features(x)[0]


class TopoDecStudentUNet(nn.Module):
    def __init__(self, in_ch=10, base=32, dropout=0.10):
        super().__init__()
        self.encoder = RadarEncoder(in_ch, base, dropout=dropout)
        f = base
        self.up1 = ResUp(f * 16, f * 4, dropout=dropout)
        self.up2 = ResUp(f * 8, f * 2, dropout=dropout * 0.5)
        self.up3 = ResUp(f * 4, f, dropout=0.0)
        self.up4 = ResUp(f * 2, f, dropout=0.0)
        self.outc = OutConv(f, 1)

    def forward_features(self, x, mask_deep_ratio=0.0):
        x1, x2, x3, x4, x5 = self.encoder(x)
        if mask_deep_ratio > 0.0 and self.training:
            B, _, h, w = x5.shape
            m = (torch.rand((B, 1, h, w), device=x5.device) > mask_deep_ratio).float()
            x5_m = x5 * m
        else:
            x5_m = x5
        u = self.up1(x5_m, x4)
        u = self.up2(u, x3)
        u = self.up3(u, x2)
        u = self.up4(u, x1)
        return self.outc(u), x5, u

    def forward(self, x):
        return self.forward_features(x, 0.0)[0]


def load_v2_pretrain_pool():
    """Stream pretrain chunks to disk-backed memmaps to keep host RAM usage low."""
    chunks = sorted(glob.glob(os.path.join(CHUNKS_V2_DIR, "*.npz")))
    assert len(chunks) > 0, f"Không tìm thấy chunk .npz nào trong {CHUNKS_V2_DIR}!"

    pm_dir = os.path.join(PRETRAIN_V2_DIR, "pool_memmap")
    os.makedirs(pm_dir, exist_ok=True)
    meta_p = os.path.join(pm_dir, "pool_stats.json")
    sar_p = os.path.join(pm_dir, "sar_fp16.dat")
    opt_p = os.path.join(pm_dir, "opt_fp16.dat")
    terr_p = os.path.join(pm_dir, "terr_fp16.dat")
    w_p = os.path.join(pm_dir, "weights.npz")

    if os.path.exists(meta_p) and os.path.exists(sar_p) and os.path.exists(opt_p) and os.path.exists(terr_p) and os.path.exists(w_p):
        with open(meta_p, "r", encoding="utf-8") as f:
            stats = json.load(f)
        N = stats["n_pairs"]
        wz = np.load(w_p)
        sar_mm = np.memmap(sar_p, dtype=np.float16, mode="r", shape=(N, 2, 256, 256))
        opt_mm = np.memmap(opt_p, dtype=np.float16, mode="r", shape=(N, 6, 256, 256))
        terr_mm = np.memmap(terr_p, dtype=np.float16, mode="r", shape=(N, 3, 256, 256))
        print(f"[Stage 2 Pool V2 - Memmap Cache] {stats}", flush=True)
        return sar_mm, opt_mm, terr_mm, wz["wc"], wz["wt"], wz["wr"], stats

    # Quét lượt 1 nhẹ để lấy tổng số cặp N
    counts = []
    for cp in chunks:
        with np.load(cp) as z:
            counts.append(int(z["w_rel"].shape[0]))
    N = sum(counts)
    print(f"[Stage 2 Pool V2] Đang stream {N} cặp từ {len(chunks)} chunks ra memmap ({pm_dir})...", flush=True)

    sar_mm = np.memmap(sar_p, dtype=np.float16, mode="w+", shape=(N, 2, 256, 256))
    opt_mm = np.memmap(opt_p, dtype=np.float16, mode="w+", shape=(N, 6, 256, 256))
    terr_mm = np.memmap(terr_p, dtype=np.float16, mode="w+", shape=(N, 3, 256, 256))
    pc = np.zeros(N, dtype=np.float32)
    dt = np.zeros(N, dtype=np.float32)
    wc = np.zeros(N, dtype=np.float32)
    wt = np.zeros(N, dtype=np.float32)
    wr = np.zeros(N, dtype=np.float32)

    cur = 0
    for cp, n_i in zip(chunks, counts):
        with np.load(cp) as z:
            sar_mm[cur:cur + n_i] = z["sar"]
            opt_mm[cur:cur + n_i] = z["opt"]
            terr_mm[cur:cur + n_i] = z["terrain"]
            pc[cur:cur + n_i] = z["p_cloud"].astype(np.float32)
            dt[cur:cur + n_i] = z["delta_t"].astype(np.float32)
            wc[cur:cur + n_i] = z["w_cloud"].astype(np.float32)
            wt[cur:cur + n_i] = z["w_time"].astype(np.float32)
            wr[cur:cur + n_i] = z["w_rel"].astype(np.float32)
        cur += n_i

    sar_mm.flush(); opt_mm.flush(); terr_mm.flush()
    del sar_mm, opt_mm, terr_mm
    np.savez(w_p, pc=pc, dt=dt, wc=wc, wt=wt, wr=wr)

    stats = {
        "n_chunks": len(chunks),
        "n_pairs": int(N),
        "mean_p_cloud": round(float(pc.mean()), 4),
        "mean_delta_t_days": round(float(dt.mean()), 4),
        "mean_w_cloud": round(float(wc.mean()), 4),
        "mean_w_time": round(float(wt.mean()), 4),
        "mean_w_rel": round(float(wr.mean()), 4),
        "pairs_wrel_ge_030": int((wr >= 0.30).sum()),
    }
    with open(meta_p, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"[Stage 2 Pool V2] Hoàn tất stream memmap: {stats}", flush=True)

    sar_mm = np.memmap(sar_p, dtype=np.float16, mode="r", shape=(N, 2, 256, 256))
    opt_mm = np.memmap(opt_p, dtype=np.float16, mode="r", shape=(N, 6, 256, 256))
    terr_mm = np.memmap(terr_p, dtype=np.float16, mode="r", shape=(N, 3, 256, 256))
    return sar_mm, opt_mm, terr_mm, wc, wt, wr, stats


def train_and_cache_teacher_v2(opt_arr, wr_arr):
    meta_p = os.path.join(CACHE_DIR, "cache_meta.json")
    z_p = os.path.join(CACHE_DIR, "z_opt_fp16.dat")
    pt_p = os.path.join(CACHE_DIR, "p_t_u8.dat")
    sdf_p = os.path.join(CACHE_DIR, "sdf_i8.dat")
    N = len(wr_arr)

    if os.path.exists(meta_p) and os.path.exists(z_p) and os.path.exists(pt_p) and os.path.exists(sdf_p):
        with open(meta_p, "r") as f:
            m = json.load(f)
        if m.get("n") == N:
            print(f"[Teacher Cache V2] Tái sử dụng cache {N} mẫu ({m['teacher_sec']}s).", flush=True)
            return m["teacher_sec"]

    set_seed(SEED)
    t0 = time.time()
    teacher = OpticalTeacherUNet(6, 32).to(DEVICE)
    opt_samples = []

    train_csv = os.path.join(SEN1_DIR, "splits", "flood_handlabeled", "flood_train_data.csv")
    with open(train_csv, "r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    for s1_fn, lbl_fn in rows:
        s2_p = os.path.join(SEN1_DIR, "data", "flood_events", "HandLabeled", "S2Hand", s1_fn.replace("_S1Hand.tif", "_S2Hand.tif"))
        lb_p = os.path.join(SEN1_DIR, "data", "flood_events", "HandLabeled", "LabelHand", lbl_fn)
        if not (os.path.exists(s2_p) and os.path.exists(lb_p)):
            continue
        with rasterio.open(s2_p) as s2, rasterio.open(lb_p) as l:
            s2_6 = normalize_s2_6bands(s2.read([2, 3, 4, 8, 12, 13]).astype(np.float32))
            y = l.read(1).astype(np.float32)
        y[y == 255] = -1.0
        for y0 in (0, 256):
            for x0 in (0, 256):
                yp = y[y0:y0 + 256, x0:x0 + 256]
                if np.any(yp == 1.0) and np.any(yp == 0.0):
                    opt_samples.append((s2_6[:, y0:y0 + 256, x0:x0 + 256], yp[np.newaxis, :, :]))

    hi_idx = np.where(wr_arr >= 0.70)[0][:800]
    for i in hi_idx:
        o6 = opt_arr[i].astype(np.float32)
        g, nir, swir = o6[1], o6[3], o6[4]
        mndwi = (g - swir) / (g + swir + 1e-6)
        ndwi = (g - nir) / (g + nir + 1e-6)
        lbl = np.full((1, 256, 256), -1.0, dtype=np.float32)
        lbl[0, (mndwi > 0.05) & (ndwi > 0.0)] = 1.0
        lbl[0, (mndwi < -0.10) & (ndwi < -0.05)] = 0.0
        if np.any(lbl == 1.0) and np.any(lbl == 0.0):
            opt_samples.append((o6, lbl))

    class OptDS(Dataset):
        def __init__(self, items): self.items = items
        def __len__(self): return len(self.items)
        def __getitem__(self, idx):
            x, y = self.items[idx]
            return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())

    loader = DataLoader(OptDS(opt_samples), batch_size=8, shuffle=True)
    crit = HybridBCEDiceLoss()
    opt = torch.optim.AdamW(teacher.parameters(), lr=4e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))
    for _ in range(14):
        teacher.train()
        for xo, yo in loader:
            xo, yo = xo.to(DEVICE), yo.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                loss = crit(teacher(xo), yo)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()

    teacher.eval()
    print(f"[Teacher V2] Huấn luyện xong trên {len(opt_samples)} mẫu S2 ({time.time()-t0:.1f}s). Đang cache {N} mẫu...", flush=True)

    z_mm = np.memmap(z_p, dtype=np.float16, mode="w+", shape=(N, 256, 16, 16))
    pt_mm = np.memmap(pt_p, dtype=np.uint8, mode="w+", shape=(N, 256, 256))
    sdf_mm = np.memmap(sdf_p, dtype=np.int8, mode="w+", shape=(N, 256, 256))

    with torch.no_grad():
        for start in range(0, N, 16):
            end = min(start + 16, N)
            xo = torch.from_numpy(opt_arr[start:end].astype(np.float32)).to(DEVICE)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                logits_t, feat_t, _ = teacher.forward_features(xo)
                p_t = torch.sigmoid(logits_t)[:, 0]
            z_mm[start:end] = feat_t.half().cpu().numpy()
            pt_np = p_t.float().cpu().numpy()
            pt_mm[start:end] = np.clip(np.round(pt_np * 255.0), 0, 255).astype(np.uint8)
            for bi in range(end - start):
                idx = start + bi
                if wr_arr[idx] < 0.30:
                    sdf_mm[idx] = 127
                    continue
                fg = pt_np[bi] >= 0.5
                if not fg.any():
                    sdf_mm[idx] = 127
                elif fg.all():
                    sdf_mm[idx] = -127
                else:
                    d_out = distance_transform_edt(~fg)
                    d_in = distance_transform_edt(fg)
                    sdf = np.clip((d_out - d_in) / 30.0, -1.0, 1.0)
                    sdf_mm[idx] = np.round(sdf * 127.0).astype(np.int8)

    z_mm.flush(); pt_mm.flush(); sdf_mm.flush()
    del teacher; torch.cuda.empty_cache()
    sec = round(time.time() - t0, 2)
    with open(meta_p, "w") as f:
        json.dump({"n": N, "teacher_sec": sec, "n_teacher_samples": len(opt_samples)}, f)
    print(f"[Teacher Cache V2] Hoàn tất trong {sec}s.", flush=True)
    return sec


class PretrainV2Dataset(Dataset):
    def __init__(self, sar, terr, wr, wc, wt, need_z=True, need_pt=True, need_sdf=True):
        self.sar, self.terr = sar, terr
        self.wr, self.wc, self.wt = wr, wc, wt
        self.need_z, self.need_pt, self.need_sdf = need_z, need_pt, need_sdf
        N = len(wr)
        self.z_mm = np.memmap(os.path.join(CACHE_DIR, "z_opt_fp16.dat"), dtype=np.float16, mode="r", shape=(N, 256, 16, 16)) if need_z else None
        self.pt_mm = np.memmap(os.path.join(CACHE_DIR, "p_t_u8.dat"), dtype=np.uint8, mode="r", shape=(N, 256, 256)) if need_pt else None
        self.sdf_mm = np.memmap(os.path.join(CACHE_DIR, "sdf_i8.dat"), dtype=np.int8, mode="r", shape=(N, 256, 256)) if need_sdf else None

    def __len__(self):
        return len(self.wr)

    def __getitem__(self, i):
        z_t = torch.from_numpy(np.array(self.z_mm[i], dtype=np.float32)) if self.need_z else torch.empty(1)
        pt_t = torch.from_numpy(np.array(self.pt_mm[i], dtype=np.float32) / 255.0) if self.need_pt else torch.empty(1)
        sdf_t = torch.from_numpy(np.array(self.sdf_mm[i], dtype=np.float32) / 127.0) if self.need_sdf else torch.empty(1)
        return (
            torch.from_numpy(np.array(self.sar[i], dtype=np.float32)),
            torch.from_numpy(np.array(self.terr[i], dtype=np.float32)),
            z_t, pt_t, sdf_t,
            torch.tensor(self.wr[i], dtype=torch.float32),
            torch.tensor(self.wc[i], dtype=torch.float32),
            torch.tensor(self.wt[i], dtype=torch.float32),
        )


def infinite_loader(loader):
    while True:
        for batch in loader:
            yield batch


def phase_decoupling_loss(feat_t: torch.Tensor, feat_s: torch.Tensor, soft_mask: torch.Tensor) -> torch.Tensor:
    ft = feat_t.float() * soft_mask + feat_s.float().detach() * (1.0 - soft_mask)
    fs = feat_s.float()
    fft_t = torch.fft.rfft2(ft, norm="ortho")
    fft_s = torch.fft.rfft2(fs, norm="ortho")
    return (1.0 - torch.cos(torch.angle(fft_t) - torch.angle(fft_s))).mean()


def prototype_contrast_loss(z_t, z_s, prob_t, sdf_t, valid_m, tau=0.1):
    B, C, h, w = z_t.shape
    p_ds = F.interpolate(prob_t, size=(h, w), mode="bilinear", align_corners=False)
    s_ds = F.interpolate(sdf_t, size=(h, w), mode="nearest")
    m_ds = F.interpolate(valid_m, size=(h, w), mode="nearest") > 0.5
    fg = (p_ds >= 0.5)
    bdry = fg & (s_ds > -0.10)
    interior = fg & (~bdry)
    bg = (~fg)
    cls_masks = [bg & m_ds, interior & m_ds, bdry & m_ds]
    zt_n = F.normalize(z_t.float(), dim=1)
    zs_n = F.normalize(z_s.float(), dim=1)
    protos, valid_classes = [], []
    conf = torch.where(fg, p_ds, 1.0 - p_ds)
    for ci, cm in enumerate(cls_masks):
        w_c = cm.float() * conf
        den = w_c.sum()
        if den > 1e-3:
            protos.append(F.normalize((zt_n * w_c).sum(dim=(0, 2, 3)) / den, dim=0))
            valid_classes.append(ci)
    if len(protos) < 2:
        return torch.tensor(0.0, device=z_t.device)
    P_mat = torch.stack(protos, dim=1)
    sim = torch.matmul(zs_n.permute(0, 2, 3, 1).reshape(-1, C), P_mat) / tau
    tgt = torch.full((B, 1, h, w), -1, device=z_t.device, dtype=torch.long)
    for k_idx, orig_ci in enumerate(valid_classes):
        tgt[cls_masks[orig_ci]] = k_idx
    tgt_flat = tgt.view(-1)
    keep = tgt_flat >= 0
    if not keep.any():
        return torch.tensor(0.0, device=z_t.device)
    log_probs = F.log_softmax(sim[keep], dim=1)
    probs = torch.exp(log_probs)
    t_k = tgt_flat[keep].unsqueeze(1)
    return ((1.0 - probs.gather(1, t_k).squeeze(1)).detach() ** 2 * (-log_probs.gather(1, t_k).squeeze(1))).mean()


def pretrain_garg_kd_steps(ds, total_steps=TOTAL_STEPS):
    set_seed(SEED)
    t0 = time.time()
    loader = DataLoader(ds, batch_size=MICRO_BATCH, shuffle=True, drop_last=True, num_workers=0)
    it = infinite_loader(loader)
    student = RACPLRadarUNet(10, 1, 32, dropout=0.10).to(DEVICE)
    opt = torch.optim.AdamW(student.parameters(), lr=3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    loss_hist = []
    running = 0.0
    for step in range(1, total_steps + 1):
        student.train()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(ACCUM):
            sar2, terr3, _, pt, _, _, _, _ = next(it)
            sar2, terr3, pt = sar2.to(DEVICE), terr3.to(DEVICE), pt.to(DEVICE).unsqueeze(1)
            x10 = build_sar10_with_terrain_gpu(sar2, terr3)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                loss = F.binary_cross_entropy_with_logits(student(x10), pt) / ACCUM
            scaler.scale(loss).backward()
            step_loss += float(loss.item())
        scaler.step(opt); scaler.update(); sch.step()
        running += step_loss
        if step % 500 == 0:
            avg_l = round(running / 500.0, 5)
            loss_hist.append({"step": step, "loss": avg_l})
            print(f"    [Cross-Modal KD] step {step}/{total_steps} loss={avg_l:.4f} ({time.time()-t0:.1f}s)", flush=True)
            running = 0.0

    sd = {k: v.cpu() for k, v in student.state_dict().items()}
    del student, opt, sch, scaler; torch.cuda.empty_cache()
    return sd, round(time.time() - t0, 2), loss_hist


def pretrain_topodec_kd_steps(ds, total_steps=TOTAL_STEPS):
    set_seed(SEED)
    t0 = time.time()
    loader = DataLoader(ds, batch_size=MICRO_BATCH, shuffle=True, drop_last=True, num_workers=0)
    it = infinite_loader(loader)
    student = TopoDecStudentUNet(10, 32, dropout=0.10).to(DEVICE)
    proj_t = nn.Sequential(nn.Conv2d(256, 128, 1), nn.BatchNorm2d(128), nn.ReLU(), nn.Conv2d(128, 128, 1)).to(DEVICE)
    proj_s = nn.Sequential(nn.Conv2d(256, 128, 1), nn.BatchNorm2d(128), nn.ReLU(), nn.Conv2d(128, 128, 1)).to(DEVICE)
    opt = torch.optim.AdamW(list(student.parameters()) + list(proj_t.parameters()) + list(proj_s.parameters()), lr=3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))
    crit_task = HybridBCEDiceLoss()
    warmup_steps = int(0.20 * total_steps)

    loss_hist = []
    running = 0.0
    for step in range(1, total_steps + 1):
        student.train(); proj_t.train(); proj_s.train()
        if step <= warmup_steps:
            lam_kd, mu_sdf = 0.0, 0.0
        else:
            padj = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            lam_kd = 0.04 + 0.04 * (0.5 * (1.0 + math.cos(math.pi * padj)))
            mu_sdf = 0.005 + 0.045 * (0.5 * (1.0 - math.cos(math.pi * padj)))

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(ACCUM):
            sar2, terr3, zt, pt, sdf_t, wr, _, _ = next(it)
            sar2, terr3, zt = sar2.to(DEVICE), terr3.to(DEVICE), zt.to(DEVICE)
            pt, sdf_t, wr = pt.to(DEVICE).unsqueeze(1), sdf_t.to(DEVICE).unsqueeze(1), wr.to(DEVICE)
            x10 = build_sar10_with_terrain_gpu(sar2, terr3)
            m_valid = (wr >= 0.30).float().view(-1, 1, 1, 1) * ((sar2[:, :1] != 0.0) & (sar2[:, :1] > -34.5)).float()
            y_pseudo = torch.where(m_valid > 0.5, (pt >= 0.5).float(), torch.full_like(pt, -1.0))

            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                logits_s, feat_s, _ = student.forward_features(x10, mask_deep_ratio=0.50 if step > warmup_steps else 0.0)
                loss_task = crit_task(logits_s, y_pseudo) if m_valid.sum() > 10 else logits_s.sum() * 0.0

            if step > warmup_steps and m_valid.sum() > 10:
                m_sdf = m_valid * (torch.abs(sdf_t) < 0.3).float()
                sdf_s = 1.0 - 2.0 * torch.sigmoid(logits_s.float())
                loss_sdf = F.smooth_l1_loss(sdf_s * m_sdf, sdf_t * m_sdf, reduction="sum") / (m_sdf.sum() + 1e-6)
                loss_proto = prototype_contrast_loss(proj_t(zt), proj_s(feat_s.float()), pt, sdf_t, m_valid)
                m_deep = F.avg_pool2d(F.interpolate(m_valid, size=zt.shape[2:], mode="nearest"), 3, stride=1, padding=1)
                loss_phase = phase_decoupling_loss(zt, feat_s, m_deep)
                loss = (loss_task + lam_kd * (loss_proto + 0.5 * loss_phase) + mu_sdf * loss_sdf) / ACCUM
            else:
                loss = loss_task / ACCUM
            scaler.scale(loss).backward()
            step_loss += float(loss.item())

        scaler.step(opt); scaler.update(); sch.step()
        running += step_loss
        if step % 500 == 0:
            avg_l = round(running / 500.0, 5)
            loss_hist.append({"step": step, "loss": avg_l})
            print(f"    [TopoDec-KD] step {step}/{total_steps} loss={avg_l:.4f} ({time.time()-t0:.1f}s)", flush=True)
            running = 0.0

    sd = {k: v.cpu() for k, v in student.state_dict().items()}
    del student, proj_t, proj_s, opt, sch, scaler; torch.cuda.empty_cache()
    return sd, round(time.time() - t0, 2), loss_hist


def pretrain_racpl_steps(ds, mode="full", total_steps=TOTAL_STEPS):
    """Tiền huấn luyện RA-CPL theo đúng Công thức (2) chia đều theo cỡ batch B, cố định đúng TOTAL_STEPS."""
    set_seed(SEED)
    t0 = time.time()
    loader = DataLoader(ds, batch_size=MICRO_BATCH, shuffle=True, drop_last=True, num_workers=0)
    it = infinite_loader(loader)
    e_sar = RadarEncoder(10, 32, dropout=0.10).to(DEVICE)
    predictor = CrossModalPredictor(256).to(DEVICE)
    opt = torch.optim.AdamW(list(e_sar.parameters()) + list(predictor.parameters()), lr=3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    loss_hist = []
    running = 0.0
    for step in range(1, total_steps + 1):
        e_sar.train(); predictor.train()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(ACCUM):
            sar2, terr3, z_opt, _, _, wr, wc, wt = next(it)
            sar2, terr3, z_opt = sar2.to(DEVICE), terr3.to(DEVICE), z_opt.to(DEVICE)
            x10 = build_sar10_with_terrain_gpu(sar2, terr3)
            if mode == "full":
                weights = wr.to(DEVICE)
            elif mode == "no_wtime":
                weights = wc.to(DEVICE)
            elif mode == "no_wcloud":
                weights = wt.to(DEVICE)
            elif mode == "unweighted":
                weights = torch.ones_like(wr, device=DEVICE)
            else:
                raise ValueError(mode)

            xm, lmask = apply_patch_masking(x10, mask_ratio=0.60, patch_size=16)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                _, _, _, _, z_sar = e_sar(xm)
                pred_opt = predictor(z_sar)
                sq_err = (pred_opt - z_opt) ** 2
                masked_err = (sq_err * lmask).sum(dim=(1, 2, 3)) / (lmask.sum(dim=(1, 2, 3)) * z_opt.shape[1] + 1e-8)
                loss = (masked_err * weights).mean() / ACCUM
            scaler.scale(loss).backward()
            step_loss += float(loss.item())

        scaler.step(opt); scaler.update(); sch.step()
        running += step_loss
        if step % 500 == 0:
            avg_l = round(running / 500.0, 5)
            loss_hist.append({"step": step, "loss": avg_l})
            print(f"    [RA-CPL {mode:10s}] step {step}/{total_steps} loss={avg_l:.5f} ({time.time()-t0:.1f}s)", flush=True)
            running = 0.0

    sd = {k: v.cpu() for k, v in e_sar.state_dict().items()}
    del e_sar, predictor, opt, sch, scaler; torch.cuda.empty_cache()
    return sd, round(time.time() - t0, 2), loss_hist


def main():
    parser = argparse.ArgumentParser(description="Stage 2 Pretraining (Cross-Modal KD, TopoDec-KD, RA-CPL)")
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        choices=["cross_modal_kd", "topodec_kd", "racpl_full", "racpl_no_wtime", "racpl_no_wcloud", "racpl_unweighted"],
        help="Optional subset of branches to pretrain (default: all 6 branches)",
    )
    args = parser.parse_args()
    selected = set(args.only) if args.only else {
        "cross_modal_kd", "topodec_kd", "racpl_full", "racpl_no_wtime", "racpl_no_wcloud", "racpl_unweighted"
    }

    t_all = time.time()
    sar, opt, terr, wc, wt, wr, pool_stats = load_v2_pretrain_pool()
    teacher_sec = train_and_cache_teacher_v2(opt, wr)
    del opt

    summary = {}
    if os.path.exists(SUMMARY_JSON):
        with open(SUMMARY_JSON, "r", encoding="utf-8") as f:
            summary = json.load(f)
    summary["pool_stats"] = pool_stats
    summary["total_steps"] = TOTAL_STEPS
    summary["eff_batch_size"] = MICRO_BATCH * ACCUM
    summary["teacher_cache_sec"] = teacher_sec
    summary.setdefault("branches", {})

    def save_sum():
        with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    # 1. Cross-Modal KD
    p_garg = os.path.join(CKPT_DIR, "cross_modal_kd.pt")
    if "cross_modal_kd" in selected:
        if not os.path.exists(p_garg):
            print("\n--- Pretrain 1/6: Cross-Modal KD (5.000 steps) ---", flush=True)
            ds = PretrainV2Dataset(sar, terr, wr, wc, wt, need_z=False, need_pt=True, need_sdf=False)
            sd, sec, hist = pretrain_garg_kd_steps(ds, TOTAL_STEPS)
            torch.save(sd, p_garg)
            summary["branches"]["cross_modal_kd"] = {"sec": sec, "n_pairs": pool_stats["n_pairs"], "steps": TOTAL_STEPS, "loss_hist": hist}
            save_sum()
        else:
            print("[Skip] Đã có cross_modal_kd.pt", flush=True)

    # 2. TopoDec-KD
    p_topo = os.path.join(CKPT_DIR, "topodec_kd.pt")
    if "topodec_kd" in selected:
        if not os.path.exists(p_topo):
            print("\n--- Pretrain 2/6: TopoDec-KD (5.000 steps) ---", flush=True)
            ds = PretrainV2Dataset(sar, terr, wr, wc, wt, need_z=True, need_pt=True, need_sdf=True)
            sd, sec, hist = pretrain_topodec_kd_steps(ds, TOTAL_STEPS)
            torch.save(sd, p_topo)
            summary["branches"]["topodec_kd"] = {"sec": sec, "n_pairs": pool_stats["n_pairs"], "steps": TOTAL_STEPS, "loss_hist": hist}
            save_sum()
        else:
            print("[Skip] Đã có topodec_kd.pt", flush=True)

    # 3-6. RA-CPL 4 variants (full, no_wtime, no_wcloud, unweighted)
    if any(f"racpl_{m}" in selected for m in ["full", "no_wtime", "no_wcloud", "unweighted"]):
        ds_racpl = PretrainV2Dataset(sar, terr, wr, wc, wt, need_z=True, need_pt=False, need_sdf=False)
        for idx, mode in enumerate(["full", "no_wtime", "no_wcloud", "unweighted"], 3):
            if f"racpl_{mode}" not in selected:
                continue
            p_rc = os.path.join(CKPT_DIR, f"racpl_{mode}.pt")
            if not os.path.exists(p_rc):
                print(f"\n--- Pretrain {idx}/6: RA-CPL {mode} (5.000 steps) ---", flush=True)
                sd, sec, hist = pretrain_racpl_steps(ds_racpl, mode=mode, total_steps=TOTAL_STEPS)
                torch.save(sd, p_rc)
                summary["branches"][f"racpl_{mode}"] = {"sec": sec, "n_pairs": pool_stats["n_pairs"], "steps": TOTAL_STEPS, "loss_hist": hist}
                save_sum()
            else:
                print(f"[Skip] Đã có racpl_{mode}.pt", flush=True)

    summary["stage2_wall_sec"] = round(time.time() - t_all, 2)
    save_sum()
    print(f"\n=== HOÀN TẤT STAGE 2 TRONG {summary['stage2_wall_sec']}s -> {SUMMARY_JSON} ===", flush=True)


if __name__ == "__main__":
    main()


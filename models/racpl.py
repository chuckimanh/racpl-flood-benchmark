"""RA-CPL modules: RadarEncoder, OpticalEncoder, CrossModalPredictor, reliability weighting, and RACPLRadarUNet."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.unet import ResDoubleConv, ResDown, ResUp, OutConv


class RadarEncoder(nn.Module):
    """Bộ mã hóa Radar E_SAR trích xuất đặc trưng đa tỷ lệ cho cả Pre-training và U-Net Decoder."""
    def __init__(self, in_channels: int = 10, base_features: int = 32, dropout: float = 0.1):
        super().__init__()
        f = base_features
        self.inc = ResDoubleConv(in_channels, f, dropout=0.0)
        self.down1 = ResDown(f, f * 2, dropout=dropout * 0.5)
        self.down2 = ResDown(f * 2, f * 4, dropout=dropout)
        self.down3 = ResDown(f * 4, f * 8, dropout=dropout)
        self.down4 = ResDown(f * 8, f * 8, dropout=dropout)

    def forward(self, x):
        x1 = self.inc(x)      # (B, f, H, W)
        x2 = self.down1(x1)   # (B, 2f, H/2, W/2)
        x3 = self.down2(x2)   # (B, 4f, H/4, W/4)
        x4 = self.down3(x3)   # (B, 8f, H/8, W/8)
        x5 = self.down4(x4)   # (B, 8f, H/16, W/16)
        return x1, x2, x3, x4, x5


class OpticalEncoder(nn.Module):
    """Bộ mã hóa Quang học E_OPT nhận 6 kênh Sentinel-2 (B2, B3, B4, B8, B11, B12)."""
    def __init__(self, in_channels: int = 6, base_features: int = 32):
        super().__init__()
        f = base_features
        self.net = nn.Sequential(
            ResDoubleConv(in_channels, f),
            ResDown(f, f * 2),
            ResDown(f * 2, f * 4),
            ResDown(f * 4, f * 8),
            ResDown(f * 8, f * 8),
        )

    def forward(self, x_opt):
        return self.net(x_opt)  # (B, 8f, H/16, W/16)


class CrossModalPredictor(nn.Module):
    """Mạng dự đoán đặc trưng ẩn quang học Z_OPT từ đặc trưng ẩn Radar Z_SAR."""
    def __init__(self, latent_dim: int = 256):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(latent_dim, latent_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(latent_dim),
            nn.GELU(),
            nn.Conv2d(latent_dim, latent_dim, kernel_size=1),
        )

    def forward(self, z_sar):
        return self.proj(z_sar)


def compute_reliability_factor(p_cloud: float, delta_t_days: float, sigma_t: float = 3.0) -> float:
    """
    Tính Hệ số Độ tin cậy w_rel = w_cloud * w_time theo công thức RA-CPL:
      - w_cloud = 1.0 - p_cloud (p_cloud trong [0, 1])
      - w_time  = exp(-delta_t_days / sigma_t) với sigma_t = 3.0 ngày
    """
    w_cloud = max(0.0, min(1.0, 1.0 - float(p_cloud)))
    w_time = math.exp(-abs(float(delta_t_days)) / float(sigma_t))
    return w_cloud * w_time


def apply_patch_masking(x_sar: torch.Tensor, patch_size: int = 16, mask_ratio: float = 0.6):
    """
    Che ngẫu nhiên 50%-75% các ô (patches) trên ảnh Radar đầu vào.
    Trả về:
      - x_masked: (B, C, H, W) ảnh SAR đã bị che ô
      - latent_mask: (B, 1, H//16, W//16) mặt nạ nhị phân tại không gian ẩn (1 = ô bị che)
    """
    B, C, H, W = x_sar.shape
    gh, gw = H // patch_size, W // patch_size
    n_patches = gh * gw
    n_mask = max(1, int(n_patches * mask_ratio))

    latent_mask = torch.zeros((B, 1, gh, gw), device=x_sar.device, dtype=x_sar.dtype)
    for b in range(B):
        idx = torch.randperm(n_patches, device=x_sar.device)[:n_mask]
        flat = latent_mask[b, 0].view(-1)
        flat[idx] = 1.0

    pixel_mask = F.interpolate(latent_mask, size=(H, W), mode="nearest")
    x_masked = x_sar * (1.0 - pixel_mask)
    return x_masked, latent_mask


class RACPLPretrainer(nn.Module):
    """Mô-đun tiền huấn luyện tự giám sát liên phương thức có xét độ tin cậy."""
    def __init__(self, sar_channels: int = 10, opt_channels: int = 6, base_features: int = 32):
        super().__init__()
        self.e_sar = RadarEncoder(in_channels=sar_channels, base_features=base_features, dropout=0.1)
        self.e_opt = OpticalEncoder(in_channels=opt_channels, base_features=base_features)
        self.predictor = CrossModalPredictor(latent_dim=base_features * 8)

    def forward_masked_loss(self, x_sar, x_opt, w_rel_batch, epsilon: float = 0.05, mask_ratio: float = 0.6):
        """
        Tính hàm mất mát tiền huấn luyện L_pretrain trên các ô bị che,
        tự động bỏ qua (gate = 0) các mẫu có w_rel < epsilon.
        """
        x_masked, latent_mask = apply_patch_masking(x_sar, patch_size=16, mask_ratio=mask_ratio)
        _, _, _, _, z_sar = self.e_sar(x_masked)
        pred_opt = self.predictor(z_sar)

        with torch.no_grad():
            z_opt = self.e_opt(x_opt)

        # Chỉ tính MSE trên các ô bị che
        sq_err = (pred_opt - z_opt) ** 2
        masked_err = (sq_err * latent_mask).sum(dim=(1, 2, 3)) / (latent_mask.sum(dim=(1, 2, 3)) * z_opt.shape[1] + 1e-8)

        # Cổng lọc độ tin cậy: nếu w_rel < epsilon -> bỏ qua cập nhật (trọng số = 0)
        weights = torch.where(w_rel_batch >= epsilon, w_rel_batch, torch.zeros_like(w_rel_batch))
        if weights.sum() < 1e-6:
            return None
        return (masked_err * weights).sum() / (weights.sum() + 1e-8)


class RACPLRadarUNet(nn.Module):
    """
    Mô hình vận hành & suy luận chỉ bằng Radar (Bước 3 RA-CPL):
    Tách bỏ E_OPT và Predictor, giữ lại E_SAR đã tiền huấn luyện + U-Net Decoder.
    Luôn trả về RAW LOGITS.
    """
    def __init__(self, in_channels: int = 10, out_channels: int = 1, base_features: int = 32, dropout: float = 0.1):
        super().__init__()
        f = base_features
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.e_sar = RadarEncoder(in_channels=in_channels, base_features=f, dropout=dropout)
        self.up1 = ResUp(f * 16, f * 4, dropout=dropout)
        self.up2 = ResUp(f * 8, f * 2, dropout=dropout * 0.5)
        self.up3 = ResUp(f * 4, f, dropout=0.0)
        self.up4 = ResUp(f * 2, f, dropout=0.0)
        self.outc = OutConv(f, out_channels)

    def forward(self, x):
        x1, x2, x3, x4, x5 = self.e_sar(x)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


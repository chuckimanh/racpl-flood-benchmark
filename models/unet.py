"""Pure PyTorch U-Net, ResSE building blocks, and SAR/terrain feature helpers."""

import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    """(Convolution => [BN] => ReLU) * 2"""
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class Down(nn.Module):
    """Downscaling with maxpool then double conv"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)

class Up(nn.Module):
    """Upscaling then double conv with skip connection"""
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        # If bilinear, use standard upsample to reduce parameters
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # Input tensor is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)

class PureUNet(nn.Module):
    """
    Mô hình U-Net thuần chuẩn hóa:
    - in_channels: số kênh đầu vào (3 cho DEM/Slope/Rain; 2 cho SAR VV/VH).
    - out_channels: 1 (độ sâu nước tính bằng mét hoặc xác suất ngập).
    - task: 'regression' (cho mô phỏng ngập) hoặc 'segmentation' (cho bóc tách viễn thám).
    """
    def __init__(self, in_channels=3, out_channels=1, base_features=32, bilinear=True, task='regression'):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.bilinear = bilinear
        self.task = task

        f = base_features
        self.inc = DoubleConv(in_channels, f)
        self.down1 = Down(f, f * 2)
        self.down2 = Down(f * 2, f * 4)
        self.down3 = Down(f * 4, f * 8)
        factor = 2 if bilinear else 1
        self.down4 = Down(f * 8, f * 16 // factor)

        self.up1 = Up(f * 16, f * 8 // factor, bilinear)
        self.up2 = Up(f * 8, f * 4 // factor, bilinear)
        self.up3 = Up(f * 4, f * 2 // factor, bilinear)
        self.up4 = Up(f * 2, f, bilinear)
        self.outc = OutConv(f, out_channels)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)

        if self.task == 'regression':
            # Độ sâu ngập luôn >= 0 mét (sử dụng hàm ReLU để triệt tiêu số âm phi vật lý)
            return F.relu(logits)
        elif self.task == 'segmentation':
            # Bóc tách phân đoạn nhị phân: trả về xác suất ngập [0.0, 1.0]
            return torch.sigmoid(logits)
        return logits


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention block."""
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(mid, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class ResDoubleConv(nn.Module):
    """Residual double 3x3 conv with BatchNorm, GELU, optional Dropout2d, and SE attention."""
    def __init__(self, in_channels: int, out_channels: int, mid_channels: int = None, dropout: float = 0.0):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.GELU(),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.skip = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if in_channels != out_channels
            else nn.Identity()
        )
        self.se = SEBlock(out_channels)
        self.act = nn.GELU()

    def forward(self, x):
        out = self.conv(x) + self.skip(x)
        out = self.se(out)
        return self.act(out)


class ResDown(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool2d(2),
            ResDoubleConv(in_channels, out_channels, dropout=dropout),
        )

    def forward(self, x):
        return self.block(x)


class ResUp(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv = ResDoubleConv(in_channels, out_channels, in_channels // 2, dropout=dropout)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        if diffY != 0 or diffX != 0:
            x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        return self.conv(torch.cat([x2, x1], dim=1))


class ResSEUNet(nn.Module):
    """Residual + Squeeze-and-Excitation U-Net returning raw logits."""
    def __init__(self, in_channels: int = 5, out_channels: int = 1, base_features: int = 32, dropout: float = 0.1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        f = base_features

        self.inc = ResDoubleConv(in_channels, f, dropout=0.0)
        self.down1 = ResDown(f, f * 2, dropout=dropout * 0.5)
        self.down2 = ResDown(f * 2, f * 4, dropout=dropout)
        self.down3 = ResDown(f * 4, f * 8, dropout=dropout)
        self.down4 = ResDown(f * 8, f * 8, dropout=dropout)

        self.up1 = ResUp(f * 16, f * 4, dropout=dropout)
        self.up2 = ResUp(f * 8, f * 2, dropout=dropout * 0.5)
        self.up3 = ResUp(f * 4, f, dropout=0.0)
        self.up4 = ResUp(f * 2, f, dropout=0.0)
        self.outc = OutConv(f, out_channels)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


def build_sar_physics_features(vv_db, vh_db):
    """
    Sinh 5 kênh đặc trưng vật lý từ 2 kênh Sentinel-1 SAR (VV, VH theo dB):
      0. VV_norm       : Tán xạ đồng phân cực VV chuẩn hóa [-25, -5] dB -> [0, 1]
      1. VH_norm       : Tán xạ chéo phân cực VH chuẩn hóa [-35, -5] dB -> [0, 1]
      2. PolDiff_norm  : Hiệu phân cực (VV - VH) chuẩn hóa [0, 15] dB -> [0, 1]
      3. JointWater    : Chỉ số nước tổ hợp -(VV + VH) chuẩn hóa [20, 55] -> [0, 1]
      4. VV_LocalStd   : Độ lệch chuẩn cục bộ 5x5 của VV_norm (phân biệt nước phẳng vs địa hình nhám)
    Trả về mảng float32 shape (5, H, W).
    """
    import numpy as np
    from scipy.ndimage import uniform_filter

    vv = np.nan_to_num(vv_db.astype(np.float32), nan=-18.0, posinf=-5.0, neginf=-30.0)
    vh = np.nan_to_num(vh_db.astype(np.float32), nan=-24.0, posinf=-5.0, neginf=-35.0)

    vv_norm = np.clip((vv + 25.0) / 20.0, 0.0, 1.0)
    vh_norm = np.clip((vh + 35.0) / 30.0, 0.0, 1.0)
    pol_diff = np.clip((vv - vh) / 15.0, 0.0, 1.0)
    joint_water = np.clip((-(vv + vh) - 20.0) / 35.0, 0.0, 1.0)

    mean_vv = uniform_filter(vv_norm, size=5, mode='reflect')
    sq_mean_vv = uniform_filter(vv_norm * vv_norm, size=5, mode='reflect')
    local_std = np.sqrt(np.maximum(sq_mean_vv - mean_vv * mean_vv, 0.0))
    local_std_norm = np.clip(local_std / 0.25, 0.0, 1.0)

    return np.stack([vv_norm, vh_norm, pol_diff, joint_water, local_std_norm], axis=0).astype(np.float32)


def compute_terrain_features(dem, slope_deg=None, res_m: float = 50.0):
    """
    Tính 3 kênh địa hình chuẩn hóa [0, 1] đưa trực tiếp vào mạng U-Net:
      0. DEM_norm   : Cao độ địa hình chuẩn hóa [0, 150m] -> [0, 1]
      1. Slope_norm : Độ dốc địa hình (độ) chuẩn hóa [0, 30°] -> [0, 1]
      2. HAND_norm  : Height Above Nearest Drainage chuẩn hóa [0, 30m] -> [0, 1]
    """
    import numpy as np
    from scipy.ndimage import minimum_filter, distance_transform_edt

    dem_arr = np.nan_to_num(dem.astype(np.float32), nan=0.0, posinf=1000.0, neginf=0.0)
    if slope_deg is None:
        dy, dx = np.gradient(dem_arr, res_m, res_m)
        slope_arr = np.degrees(np.arctan(np.sqrt(dx * dx + dy * dy))).astype(np.float32)
    else:
        slope_arr = np.nan_to_num(slope_deg.astype(np.float32), nan=0.0)

    local_min = minimum_filter(dem_arr, size=21)
    drainage = (dem_arr - local_min <= 1.5) & (slope_arr < 4.0) & (dem_arr > -10.0)
    if np.any(drainage):
        _, (iy, ix) = distance_transform_edt(~drainage, return_indices=True)
        hand_m = np.maximum(dem_arr - dem_arr[iy, ix], 0.0)
    else:
        hand_m = np.maximum(dem_arr - local_min, 0.0)

    dem_norm = np.clip(dem_arr / 150.0, 0.0, 1.0)
    slope_norm = np.clip(slope_arr / 30.0, 0.0, 1.0)
    hand_norm = np.clip(hand_m / 30.0, 0.0, 1.0)
    return dem_norm.astype(np.float32), slope_norm.astype(np.float32), hand_norm.astype(np.float32)


def build_sar_terrain_physics_features(vv_db, vh_db, dem=None, slope_deg=None, coherence=None, res_m: float = 50.0):
    """
    Sinh 10 kênh đặc trưng đơn thời điểm (Single-date Physics + Urban/Vegetation + Terrain):
      0-4. 5 kênh vật lý SAR cơ bản (VV, VH, PolDiff, JointWater, VV_LocalStd)
      5. RVI_norm           : Radar Vegetation Index (4*VH_lin / (VV_lin + VH_lin)) bắt ngập dưới tán cây
      6. DoubleBounce_Urban : Tán xạ góc kép đô thị / Coherence (nếu có file SLC coherence)
      7. DEM_norm           : Cao độ DEM chuẩn hóa [0, 150m]
      8. Slope_norm         : Độ dốc chuẩn hóa [0, 30°]
      9. HAND_norm          : Chiều cao so với mạng thoát nước gần nhất [0, 30m]
    Trả về mảng float32 shape (10, H, W).
    """
    import numpy as np
    from scipy.ndimage import median_filter

    base5 = build_sar_physics_features(vv_db, vh_db)
    vv_norm, _, pol_diff, _, _ = base5
    _, H, W = base5.shape

    vv = np.nan_to_num(vv_db.astype(np.float32), nan=-18.0, posinf=-5.0, neginf=-30.0)
    vh = np.nan_to_num(vh_db.astype(np.float32), nan=-24.0, posinf=-5.0, neginf=-35.0)
    vv_lin = np.power(10.0, np.clip(vv, -35.0, 5.0) / 10.0)
    vh_lin = np.power(10.0, np.clip(vh, -40.0, 5.0) / 10.0)
    rvi = (4.0 * vh_lin) / (vv_lin + vh_lin + 1e-6)
    rvi_norm = np.clip(rvi / 1.5, 0.0, 1.0).astype(np.float32)

    if coherence is not None:
        double_bounce = np.clip(np.nan_to_num(coherence.astype(np.float32), nan=0.5), 0.0, 1.0)
    else:
        vv_med = median_filter(vv_norm, size=7)
        double_bounce = np.clip((vv_norm - vv_med) * 3.0 + 0.5 * pol_diff, 0.0, 1.0).astype(np.float32)

    if dem is not None:
        dem_norm, slope_norm, hand_norm = compute_terrain_features(dem, slope_deg=slope_deg, res_m=res_m)
    else:
        dem_norm = np.full((H, W), 0.25, dtype=np.float32)
        slope_norm = np.zeros((H, W), dtype=np.float32)
        hand_norm = np.full((H, W), 0.25, dtype=np.float32)

    return np.stack([
        base5[0], base5[1], base5[2], base5[3], base5[4],
        rvi_norm, double_bounce,
        dem_norm, slope_norm, hand_norm,
    ], axis=0).astype(np.float32)


class ASPPModule(nn.Module):
    """Atrous Spatial Pyramid Pooling cho ngữ cảnh ngập đa tỷ lệ."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.b0 = nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels), nn.GELU())
        self.b1 = nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=4, dilation=4, bias=False), nn.BatchNorm2d(out_channels), nn.GELU())
        self.b2 = nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=8, dilation=8, bias=False), nn.BatchNorm2d(out_channels), nn.GELU())
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(in_channels, out_channels, 1, bias=False), nn.GELU())
        self.proj = nn.Sequential(
            nn.Conv2d(out_channels * 4, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Dropout2d(0.1),
        )

    def forward(self, x):
        h, w = x.shape[2:]
        p = F.interpolate(self.pool(x), size=(h, w), mode='bilinear', align_corners=False)
        out = torch.cat([self.b0(x), self.b1(x), self.b2(x), p], dim=1)
        return self.proj(out)


class ResNet34ASPPUNet(nn.Module):
    """
    Kiến trúc thứ 2 cho Ensemble: ResNet34 Encoder + ASPP Bottleneck + SE Decoder.
    Luôn trả về RAW LOGITS.
    """
    def __init__(self, in_channels: int = 10, out_channels: int = 1, dropout: float = 0.1):
        super().__init__()
        import timm
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.encoder = timm.create_model('resnet34', features_only=True, pretrained=False, in_chans=in_channels)
        # Feature channels: [64, 64, 128, 256, 512]
        self.aspp = ASPPModule(512, 256)
        self.up4 = ResUp(256 + 256, 128, dropout=dropout)
        self.up3 = ResUp(128 + 128, 64, dropout=dropout * 0.5)
        self.up2 = ResUp(64 + 64, 48, dropout=0.0)
        self.up1 = ResUp(48 + 64, 32, dropout=0.0)
        self.final_up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            ResDoubleConv(32, 32, dropout=0.0),
            OutConv(32, out_channels),
        )

    def forward(self, x):
        f1, f2, f3, f4, f5 = self.encoder(x)
        b = self.aspp(f5)
        x = self.up4(b, f4)
        x = self.up3(x, f3)
        x = self.up2(x, f2)
        x = self.up1(x, f1)
        return self.final_up(x)



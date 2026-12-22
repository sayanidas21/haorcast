import time
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=None, d=1, groups=1, act=True):
        super().__init__()
        if p is None:
            p = ((k - 1) // 2) * d
        self.conv = nn.Conv2d(in_ch, out_ch, k, stride=s, padding=p, dilation=d, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class ResBlock(nn.Module):
    """Hardware-friendly residual block optimized for NVIDIA Tensor Cores."""
    def __init__(self, ch):
        super().__init__()
        self.block = nn.Sequential(
            ConvBNAct(ch, ch, k=3),
            ConvBNAct(ch, ch, k=3, act=False),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.block(x))


class SARSpeckleStem(nn.Module):
    """Multi-scale microwave stem (3x3 + 5x5) to suppress Sentinel-1 VV/VH speckle noise."""
    def __init__(self, in_ch=2, out_ch=32):
        super().__init__()
        half = out_ch // 2
        self.b3 = ConvBNAct(in_ch, half, k=3, s=2)
        self.b5 = ConvBNAct(in_ch, half, k=5, s=2)
        self.fuse = nn.Sequential(
            ConvBNAct(out_ch, out_ch, k=3),
            ResBlock(out_ch),
        )

    def forward(self, x):
        return self.fuse(torch.cat([self.b3(x), self.b5(x)], dim=1))


class OpticalSpectralStem(nn.Module):
    """Spectral stem for Sentinel-2 B4, B3, B2, B8."""
    def __init__(self, in_ch=4, out_ch=32):
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNAct(in_ch, out_ch, k=3, s=2),
            ResBlock(out_ch),
        )

    def forward(self, x):
        return self.stem(x)


class CrossModalGatedAttention(nn.Module):
    """
    Bidirectional Optical-SAR Gated Fusion:
    - SAR spatial gate suppresses cloud/shadow/silt corruption in optical bands.
    - Optical spatial gate suppresses radar shadow and smooth-road false positives.
    """
    def __init__(self, ch):
        super().__init__()
        mid = max(ch // 2, 16)
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch * 2, mid, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, ch * 2, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.opt_spatial_gate = nn.Sequential(
            ConvBNAct(ch * 2, mid, k=3),
            nn.Conv2d(mid, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.sar_spatial_gate = nn.Sequential(
            ConvBNAct(ch * 2, mid, k=3),
            nn.Conv2d(mid, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.out_proj = ConvBNAct(ch * 2, ch, k=1)

    def forward(self, f_opt, f_sar):
        joint = torch.cat([f_opt, f_sar], dim=1)
        w_opt, w_sar = torch.chunk(self.channel_gate(joint), 2, dim=1)
        g_opt = self.opt_spatial_gate(joint)
        g_sar = self.sar_spatial_gate(joint)
        return self.out_proj(torch.cat([f_opt * w_opt * g_opt, f_sar * w_sar * g_sar], dim=1))


class OrthogonalStripContext(nn.Module):
    """
    Anisotropic strip-pooling and orthogonal strip-convolution context head
    tailored for narrow kanda embankments and linear Haor drainage channels.
    """
    def __init__(self, ch):
        super().__init__()
        mid = ch // 2
        self.reduce = ConvBNAct(ch, mid, k=1)

        self.conv1d_h = nn.Conv1d(mid, mid, kernel_size=3, padding=1, bias=False)
        self.conv1d_v = nn.Conv1d(mid, mid, kernel_size=3, padding=1, bias=False)
        self.strip_gate = nn.Sequential(
            nn.Conv2d(mid, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.Sigmoid(),
        )

        self.horiz_strip = ConvBNAct(mid, mid, k=(1, 7), p=(0, 3))
        self.vert_strip = ConvBNAct(mid, mid, k=(7, 1), p=(3, 0))
        self.out_proj = ConvBNAct(mid * 3, ch, k=1)

    def forward(self, x):
        _, _, h, w = x.shape
        feat = self.reduce(x)

        pool_h = F.adaptive_avg_pool2d(feat, (h, 1)).squeeze(-1)
        pool_h = self.conv1d_h(pool_h).unsqueeze(-1).expand(-1, -1, h, w)

        pool_v = F.adaptive_avg_pool2d(feat, (1, w)).squeeze(-2)
        pool_v = self.conv1d_v(pool_v).unsqueeze(-2).expand(-1, -1, h, w)

        global_strip = feat * self.strip_gate(pool_h + pool_v)
        local_h = self.horiz_strip(feat)
        local_v = self.vert_strip(feat)

        return x + self.out_proj(torch.cat([global_strip, local_h, local_v], dim=1))


class BidirectionalExchange3(nn.Module):
    """Bidirectional multi-scale feature exchange across 128x128, 64x64, and 32x32 branches."""
    def __init__(self, c1=32, c2=64, c3=128):
        super().__init__()
        self.d1_to_2 = ConvBNAct(c1, c2, k=3, s=2)
        self.d1_to_3 = nn.Sequential(
            ConvBNAct(c1, c2, k=3, s=2),
            ConvBNAct(c2, c3, k=3, s=2),
        )
        self.d2_to_3 = ConvBNAct(c2, c3, k=3, s=2)

        self.u2_to_1 = ConvBNAct(c2, c1, k=1)
        self.u3_to_1 = ConvBNAct(c3, c1, k=1)
        self.u3_to_2 = ConvBNAct(c3, c2, k=1)

        self.ref1 = ResBlock(c1)
        self.ref2 = ResBlock(c2)
        self.ref3 = ResBlock(c3)

    def forward(self, f1, f2, f3):
        h1, w1 = f1.shape[2:]
        h2, w2 = f2.shape[2:]

        out1 = self.ref1(
            f1
            + F.interpolate(self.u2_to_1(f2), size=(h1, w1), mode="bilinear", align_corners=False)
            + F.interpolate(self.u3_to_1(f3), size=(h1, w1), mode="bilinear", align_corners=False)
        )
        out2 = self.ref2(
            f2
            + self.d1_to_2(f1)
            + F.interpolate(self.u3_to_2(f3), size=(h2, w2), mode="bilinear", align_corners=False)
        )
        out3 = self.ref3(f3 + self.d1_to_3(f1) + self.d2_to_3(f2))
        return out1, out2, out3


class PNetPlusPlus(nn.Module):
    """
    PNet++: Dual-Stream Optical-SAR Parallel High-Resolution & Strip-Context Network
    for Haor Flood & Levee Segmentation.
    Input : (B, 6, 256, 256) -> [B4, B3, B2, B8, VV, VH]
    Output: (B, num_classes, 256, 256) logits (plus auxiliary edge logits if return_edge=True)
    """
    def __init__(self, num_classes=3, base_ch=32):
        super().__init__()
        c0 = 24
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 6  # 32, 64, 128, 192

        # Full-Resolution (256x256) Unpooled Spatial Detail Branch for <50m kanda levees
        self.detail_branch = nn.Sequential(
            ConvBNAct(6, c0, k=3, s=1),
            ConvBNAct(c0, c0, k=3, s=1),
        )

        # Stage 1: 1/2 Resolution (128x128) Dual-Stream Stems + CMGA
        self.opt_s1 = OpticalSpectralStem(in_ch=4, out_ch=c1)
        self.sar_s1 = SARSpeckleStem(in_ch=2, out_ch=c1)
        self.cmga1 = CrossModalGatedAttention(c1)

        # Stage 2: 1/4 Resolution (64x64) Dual-Stream Encoders + CMGA
        self.opt_s2 = nn.Sequential(ConvBNAct(c1, c2, k=3, s=2), ResBlock(c2))
        self.sar_s2 = nn.Sequential(ConvBNAct(c1, c2, k=3, s=2), ResBlock(c2))
        self.cmga2 = CrossModalGatedAttention(c2)

        # Stage 3: 1/8 Resolution (32x32) Dual-Stream Encoders + CMGA
        self.opt_s3 = nn.Sequential(ConvBNAct(c2, c3, k=3, s=2), ResBlock(c3))
        self.sar_s3 = nn.Sequential(ConvBNAct(c2, c3, k=3, s=2), ResBlock(c3))
        self.cmga3 = CrossModalGatedAttention(c3)

        # Bidirectional Multi-Scale Exchange across 128x128, 64x64, and 32x32
        self.bmse = BidirectionalExchange3(c1=c1, c2=c2, c3=c3)

        # Stage 4: 1/16 Resolution (16x16) Deep Context + Orthogonal Strip-Context Head
        self.stage4_down = nn.Sequential(ConvBNAct(c3, c4, k=3, s=2), ResBlock(c4))
        self.oscm = OrthogonalStripContext(c4)

        # Multi-Scale Semantic Alignment (128x128)
        self.proj_s2 = ConvBNAct(c2, c1, k=1)
        self.proj_s3 = ConvBNAct(c3, c1, k=1)
        self.proj_s4 = ConvBNAct(c4, c1, k=1)
        self.sem_fuse = ConvBNAct(c1 * 4, c1, k=3)

        # Native 256x256 Detail + Semantic Fusion & Dual Output Heads
        self.final_fuse = ConvBNAct(c0 + c1, c1, k=3)
        self.seg_head = nn.Conv2d(c1, num_classes, kernel_size=1)
        self.edge_head = nn.Sequential(
            ConvBNAct(c1, 16, k=3),
            nn.Conv2d(16, 1, kernel_size=1),
        )

    def forward(self, x, return_edge=False):
        h, w = x.shape[2:]
        x_opt = x[:, :4, :, :]
        x_sar = x[:, 4:, :, :]

        # Native 256x256 spatial detail stream
        f_detail = self.detail_branch(x)

        # Dual-stream extraction & gated fusion at 128x128, 64x64, 32x32
        o1, s1 = self.opt_s1(x_opt), self.sar_s1(x_sar)
        f1 = self.cmga1(o1, s1)

        o2, s2 = self.opt_s2(o1), self.sar_s2(s1)
        f2 = self.cmga2(o2, s2)

        o3, s3 = self.opt_s3(o2), self.sar_s3(s2)
        f3 = self.cmga3(o3, s3)

        # Bidirectional multi-scale exchange
        f1, f2, f3 = self.bmse(f1, f2, f3)

        # Deep strip-context branch (16x16)
        f4 = self.oscm(self.stage4_down(f3))

        # Align multi-scale semantics to 128x128 first, then upsample once to 256x256
        h1, w1 = f1.shape[2:]
        p2 = F.interpolate(self.proj_s2(f2), size=(h1, w1), mode="bilinear", align_corners=False)
        p3 = F.interpolate(self.proj_s3(f3), size=(h1, w1), mode="bilinear", align_corners=False)
        p4 = F.interpolate(self.proj_s4(f4), size=(h1, w1), mode="bilinear", align_corners=False)

        sem = self.sem_fuse(torch.cat([f1, p2, p3, p4], dim=1))
        sem_up = F.interpolate(sem, size=(h, w), mode="bilinear", align_corners=False)

        fused = self.final_fuse(torch.cat([f_detail, sem_up], dim=1))
        logits = self.seg_head(fused)

        if return_edge:
            return logits, self.edge_head(fused)
        return logits


def benchmark_model(model, name, device, batch_size=8, iters=60):
    model = model.to(device).eval()
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    dummy = torch.randn(batch_size, 6, 256, 256, device=device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    with torch.no_grad():
        for _ in range(15):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(iters):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    ms_per_img = (dt * 1000.0) / batch_size
    fps = batch_size / dt
    print(f"{name:<26} | Params: {params_m:5.2f}M | Latency: {ms_per_img:5.2f} ms/img ({fps:6.1f} FPS) | Peak VRAM: {peak_mb:6.1f} MB")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Profiling on device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    pnet = PNetPlusPlus(num_classes=3, base_ch=32)
    x = torch.randn(2, 6, 256, 256, device=device)
    pnet_dev = pnet.to(device)
    out_seg, out_edge = pnet_dev(x, return_edge=True)
    assert out_seg.shape == (2, 3, 256, 256), f"Unexpected seg shape: {out_seg.shape}"
    assert out_edge.shape == (2, 1, 256, 256), f"Unexpected edge shape: {out_edge.shape}"
    print(f"Shape check passed -> Seg: {tuple(out_seg.shape)}, Edge: {tuple(out_edge.shape)}\n")

    benchmark_model(pnet, "PNet++ (Ours)", device)
    try:
        import segmentation_models_pytorch as smp
        unetpp = smp.UnetPlusPlus(encoder_name="resnet34", encoder_weights=None, in_channels=6, classes=3)
        benchmark_model(unetpp, "6-Ch U-Net++ (ResNet34)", device)
    except Exception as e:
        print(f"Skipped U-Net++ comparison ({e})")
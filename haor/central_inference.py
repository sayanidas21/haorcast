import os
import io
import sys
import csv
import math
import time
import random
import argparse
import urllib.request
from datetime import datetime, timedelta

import requests
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import ee

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from pnet_plusplus import PNetPlusPlus

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CENTRAL_RESULT_DIR = os.path.join(BASE_DIR, "central_result")
CENTRAL_BENCH_DIR = os.path.join(BASE_DIR, "central_benchmark")

EE_PROJECT = "first-outlet-489215-f9"
ENCODER_NAME = "efficientnet-b3"
NUM_CLASSES = 3

RGB_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
RGB_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

HAOR_LAT_MIN, HAOR_LAT_MAX = 24.15, 25.10
HAOR_LON_MIN, HAOR_LON_MAX = 90.75, 91.55

DEFAULT_WINDOWS = [
    ("2022-06-01", "2022-08-15"),  # 2022 Sylhet / Sunamganj mega-flood
    ("2024-06-15", "2024-08-25"),  # 2024 monsoon flood
    ("2024-08-18", "2024-09-20"),  # Aug 2024 eastern flash flood
    ("2025-01-15", "2025-03-15"),  # Dry Boro rice season check
    ("2025-06-15", "2025-08-15"),  # 2025 monsoon season
]

_EE_INITIALIZED = False


def init_ee(project_id):
    global _EE_INITIALIZED
    if not _EE_INITIALIZED:
        ee.Initialize(project=project_id)
        _EE_INITIALIZED = True


def build_pipeline_specs(pnet_tier="tier2_6000"):
    return [
        {
            "key": "rgb_unetpp",
            "short": "3-Ch\nU-Net++",
            "label": "3-Ch RGB U-Net++",
            "ckpt": "master_model.pth",
            "builder": smp.UnetPlusPlus,
            "in_channels": 3,
            "is_pnet": False,
        },
        {
            "key": "s6_unetpp",
            "short": "6-Ch\nU-Net++",
            "label": "6-Ch U-Net++",
            "ckpt": "sentinel_master_model.pth",
            "builder": smp.UnetPlusPlus,
            "in_channels": 6,
            "is_pnet": False,
        },
        {
            "key": "pnet_pp",
            "short": "PNet++\n(Ours)",
            "label": "PNet++ (Ours - Proposed)",
            "ckpt": os.path.join("checkpoints", f"pnet_plusplus_{pnet_tier}_best.pth"),
            "builder": None,
            "in_channels": 6,
            "is_pnet": True,
        },
        {
            "key": "s6_unet",
            "short": "6-Ch\nU-Net",
            "label": "6-Ch Standard U-Net",
            "ckpt": "sentinel_unet.pth",
            "builder": smp.Unet,
            "in_channels": 6,
            "is_pnet": False,
        },
        {
            "key": "s6_deeplab",
            "short": "6-Ch\nDeepLabV3+",
            "label": "6-Ch DeepLabV3+",
            "ckpt": "sentinel_deeplab.pth",
            "builder": smp.DeepLabV3Plus,
            "in_channels": 6,
            "is_pnet": False,
        },
        {
            "key": "s6_fpn",
            "short": "6-Ch\nFPN",
            "label": "6-Ch FPN",
            "ckpt": "sentinel_fpn.pth",
            "builder": smp.FPN,
            "in_channels": 6,
            "is_pnet": False,
        },
        {
            "key": "s6_manet",
            "short": "6-Ch\nMA-Net",
            "label": "6-Ch MA-Net",
            "ckpt": "sentinel_manet.pth",
            "builder": smp.MAnet,
            "in_channels": 6,
            "is_pnet": False,
        },
    ]


# ==============================================================================
# 1. 3-CHANNEL STATIC RGB BASEMAP PIPELINE
# ==============================================================================
def latlon_to_pixel(lat, lon, zoom):
    lat = max(min(lat, 85.05112878), -85.05112878)
    lat_rad = math.radians(lat)
    n = 2.0 ** zoom
    x_float = (lon + 180.0) / 360.0 * n
    y_float = (1.0 - math.log(math.tan(lat_rad) + (1.0 / math.cos(lat_rad))) / math.pi) / 2.0 * n
    return x_float * 256.0, y_float * 256.0


def build_ee_tile_region(lat, lon, zoom):
    """Exact Web Mercator 256x256 bounding geometry matching static RGB tile bounds."""
    meters_per_px = (156543.03392 * math.cos(math.radians(lat))) / (2.0 ** zoom)
    half_width = 128.0 * meters_per_px
    return ee.Geometry.Point([lon, lat]).buffer(half_width).bounds()


def fetch_single_xyz_tile(x, y, zoom, server_order, source="google"):
    n = 2 ** zoom
    x = x % n
    y = max(0, min(n - 1, y))

    google_urls = [f"https://{s}.google.com/vt/lyrs=s&x={x}&y={y}&z={zoom}" for s in server_order]
    arcgis_url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{zoom}/{y}/{x}"
    urls = [arcgis_url] + google_urls if source == "arcgis" else google_urls + [arcgis_url]

    last_err = None
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                arr = np.asarray(bytearray(resp.read()), dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is not None and bgr.size > 0:
                return cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_LINEAR)
        except Exception as e:
            last_err = e
            continue

    raise RuntimeError(f"All satellite tile servers failed at x={x}, y={y}, zoom={zoom}: {last_err}")


def fetch_static_rgb_tile(lat, lon, zoom, source="google"):
    cx, cy = latlon_to_pixel(lat, lon, zoom)
    x0 = int(round(cx)) - 128
    y0 = int(round(cy)) - 128
    x1 = x0 + 256
    y1 = y0 + 256

    tx_min, tx_max = x0 // 256, (x1 - 1) // 256
    ty_min, ty_max = y0 // 256, (y1 - 1) // 256

    nx = tx_max - tx_min + 1
    ny = ty_max - ty_min + 1
    canvas = np.zeros((ny * 256, nx * 256, 3), dtype=np.uint8)

    server_order = ["mt0", "mt1", "mt2", "mt3"]
    random.shuffle(server_order)

    for ty in range(ty_min, ty_max + 1):
        for tx in range(tx_min, tx_max + 1):
            tile_bgr = fetch_single_xyz_tile(tx, ty, zoom, server_order, source=source)
            row = (ty - ty_min) * 256
            col = (tx - tx_min) * 256
            canvas[row:row + 256, col:col + 256] = tile_bgr

    crop_x = x0 - tx_min * 256
    crop_y = y0 - ty_min * 256
    return canvas[crop_y:crop_y + 256, crop_x:crop_x + 256]


def auto_dehaze_bgr(bgr, force=False, disable=False):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    p2, p98 = float(np.percentile(gray, 2)), float(np.percentile(gray, 98))
    is_hazy = (p2 > 38.0) and ((p98 - p2) < 135.0)

    if disable or (not force and not is_hazy):
        return bgr, False

    out = np.zeros_like(bgr, dtype=np.float32)
    for c in range(3):
        chan = bgr[:, :, c].astype(np.float32)
        c_p2, c_p98 = np.percentile(chan, (2, 98))
        low = max(0.0, c_p2 - 5.0)
        high = max(215.0, float(c_p98))
        norm = np.clip((chan - low) / max(high - low, 1.0), 0.0, 1.0)
        out[:, :, c] = (norm ** 1.35) * 255.0

    return out.astype(np.uint8), True


def preprocess_rgb(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    norm = (rgb - RGB_MEAN) / RGB_STD
    return torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0)


def clean_mask(mask, min_area=15, min_river_area=None):
    river_min = min_area if min_river_area is None else min_river_area
    cleaned = np.zeros_like(mask, dtype=np.uint8)
    for cls_id, area_thresh in ((1, river_min), (2, min_area)):
        binary = (mask == cls_id).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= area_thresh:
                cleaned[labels == i] = cls_id
    return cleaned


def run_rgb_inference(model, tensor, device, river_thresh=0.35, flood_thresh=0.30, water_thresh=0.40, use_argmax=False):
    x = tensor.to(device)
    with torch.no_grad():
        _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        p1 = F.softmax(model(x), dim=1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        p2 = torch.flip(F.softmax(model(torch.flip(x, dims=[3])), dim=1), dims=[3])
        p3 = torch.flip(F.softmax(model(torch.flip(x, dims=[2])), dim=1), dims=[2])
        probs = ((p1 + p2 + p3) / 3.0).squeeze(0).cpu().numpy()

    river_prob = probs[1]
    flood_prob = probs[2]
    water_prob = river_prob + flood_prob

    if use_argmax:
        pred = np.argmax(probs, axis=0).astype(np.uint8)
    else:
        pred = np.zeros((256, 256), dtype=np.uint8)
        is_water = (
            (water_prob >= water_thresh)
            | (river_prob >= river_thresh)
            | (flood_prob >= flood_thresh)
        )
        pred[is_water & (river_prob >= flood_prob)] = 1
        pred[is_water & (flood_prob > river_prob)] = 2

    pred = clean_mask(pred, min_area=15)
    max_probs = np.max(probs, axis=0)
    water_px = pred > 0
    water_conf = float(np.mean(max_probs[water_px]) * 100.0) if np.any(water_px) else float(np.mean(max_probs) * 100.0)
    return pred, water_conf, latency_ms


# ==============================================================================
# 2. 6-CHANNEL SENTINEL-1/2 FUSION PIPELINE & CONTINUOUS JRC HYDROLOGICAL PRIOR
# ==============================================================================
def mask_s2_clouds(img):
    scl = img.select("SCL")
    clear = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10))
    return img.updateMask(clear)


def download_ee_image(ee_img, bands, region):
    url = ee_img.select(bands).toFloat().getDownloadURL({
        "format": "NPY",
        "region": region,
        "dimensions": "256x256",
        "crs": "EPSG:3857",
    })
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    raw = np.load(io.BytesIO(response.content))
    arr = np.stack([raw[b] for b in bands], axis=-1).astype(np.float32)
    if arr.shape[:2] != (256, 256):
        arr = cv2.resize(arr, (256, 256), interpolation=cv2.INTER_LINEAR)
    return arr


def get_cloud_masked_s2(region, start_date, end_date):
    s2_col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 85))
        .map(mask_s2_clouds)
    )
    if s2_col.size().getInfo() == 0:
        s2_col = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(region)
            .filterDate(start_date, end_date)
            .map(mask_s2_clouds)
        )
    s2_img = s2_col.median().select(["B4", "B3", "B2", "B8"]).unmask(0)
    return download_ee_image(s2_img, ["B4", "B3", "B2", "B8"], region)


def get_s1_sar(region, start_date, end_date):
    s1_col = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(region)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    )
    if s1_col.size().getInfo() == 0:
        dt_start = datetime.strptime(start_date, "%Y-%m-%d") - timedelta(days=30)
        dt_end = datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=30)
        s1_col = (
            ee.ImageCollection("COPERNICUS/S1_GRD")
            .filterBounds(region)
            .filterDate(dt_start.strftime("%Y-%m-%d"), dt_end.strftime("%Y-%m-%d"))
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        )
    s1_img = s1_col.median().select(["VV", "VH"]).unmask(-25)
    return download_ee_image(s1_img, ["VV", "VH"], region)


def fetch_sentinel_stack(lat, lon, start_date, end_date, project_id, zoom):
    init_ee(project_id)
    region = build_ee_tile_region(lat, lon, zoom)

    s2_arr = get_cloud_masked_s2(region, start_date, end_date)

    # Trigger gap-fill whenever ANY orbit edge or cloud hole (>2% of tile) is empty
    valid_mask = np.all(s2_arr > 0, axis=-1)
    clear_ratio = float(np.mean(valid_mask))
    if clear_ratio < 0.98:
        print(f"Optical gap/cloud cover ({(1.0 - clear_ratio)*100:.1f}% empty) -> filling from +/- 45 days...")
        dt_start = datetime.strptime(start_date, "%Y-%m-%d") - timedelta(days=45)
        dt_end = datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=45)
        wide_s2 = get_cloud_masked_s2(region, dt_start.strftime("%Y-%m-%d"), dt_end.strftime("%Y-%m-%d"))
        s2_arr = np.where(valid_mask[:, :, None], s2_arr, wide_s2)

        valid_mask_2 = np.all(s2_arr > 0, axis=-1)
        if float(np.mean(valid_mask_2)) < 0.98:
            dt_start_90 = datetime.strptime(start_date, "%Y-%m-%d") - timedelta(days=90)
            dt_end_90 = datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=90)
            wide_s2_90 = get_cloud_masked_s2(region, dt_start_90.strftime("%Y-%m-%d"), dt_end_90.strftime("%Y-%m-%d"))
            s2_arr = np.where(valid_mask_2[:, :, None], s2_arr, wide_s2_90)

    s1_arr = get_s1_sar(region, start_date, end_date)

    arr = np.concatenate([s2_arr, s1_arr], axis=-1)
    chip = np.zeros_like(arr, dtype=np.float32)
    chip[:, :, :4] = np.clip(arr[:, :, :4] / 10000.0, 0.0, 1.0)
    chip[:, :, 4:] = np.clip((arr[:, :, 4:] + 30.0) / 30.0, 0.0, 1.0)
    return chip


def fetch_jrc_permanence_prior(lat, lon, project_id, zoom):
    """
    Fetches continuous multi-decadal water occurrence (0-100%) and seasonality (0-12 mo)
    from JRC Global Surface Water with bilinear resampling.
    Quadratic seasonality weighting separates year-round river channels (11-12 mo)
    from seasonal haor depressions (6-9 mo).
    """
    init_ee(project_id)
    region = build_ee_tile_region(lat, lon, zoom)

    gsw = (
        ee.Image("JRC/GSW1_4/GlobalSurfaceWater")
        .select(["occurrence", "seasonality"])
        .unmask(0)
        .resample("bilinear")
    )
    arr = download_ee_image(gsw, ["occurrence", "seasonality"], region)
    occ_prob = np.clip(arr[:, :, 0] / 100.0, 0.0, 1.0)
    seas_prob = np.clip(arr[:, :, 1] / 12.0, 0.0, 1.0)
    return 0.60 * occ_prob + 0.40 * (seas_prob ** 2)


def compute_dry_land_veto(chip):
    """
    Multi-sensor physical land mask combining Sentinel-2 optical indices (NDVI, NDWI)
    and Sentinel-1 C-band backscatter (VV, VH) to veto false water predictions over:
      1. Dense & irrigated dry-season crops (NDVI > 0.32, NDWI < -0.15, bright co-pol VV > 0.48)
      2. Sparse crops / rough dry soil & levees (bright VV & VH + negative/near-zero NDWI)
    Leaves specular open water, turbid monsoon floodwater (NDWI > 0.05), and flooded marsh untouched.
    """
    red = chip[:, :, 0]
    green = chip[:, :, 1]
    nir = chip[:, :, 3]
    vv_norm = chip[:, :, 4]
    vh_norm = chip[:, :, 5]

    eps = 1e-6
    ndvi = (nir - red) / (nir + red + eps)
    ndwi = (green - nir) / (green + nir + eps)

    dense_veg_land = (ndvi > 0.32) & (ndwi < -0.15) & (vv_norm > 0.48)
    rough_nonwater_land = (vv_norm > 0.56) & (vh_norm > 0.36) & (ndwi < 0.05)
    return dense_veg_land | rough_nonwater_land


def disaggregate_water_with_prior(
    probs,
    perm_prior,
    jrc_weight=0.65,
    river_thresh=0.60,
    water_thresh=0.55,
    dry_land_veto=None,
    min_area=9,
    min_river_area=None,
):
    """
    Applies physical dry-vegetation/urban veto and minimum water confidence gate
    (water_thresh), then disaggregates Permanent River (1) vs. Seasonal Flood (2)
    using conditional softmax probabilities + JRC prior with connected tributary
    recovery across narrow 10m channels and 1-pixel confluence necks.
    """
    raw_pred = np.argmax(probs, axis=0).astype(np.uint8)
    water_prob = probs[1] + probs[2]
    water_mask = (raw_pred > 0) & (water_prob >= water_thresh)
    if dry_land_veto is not None:
        water_mask = water_mask & (~dry_land_veto)

    if jrc_weight <= 0.0 or perm_prior is None:
        pred = np.where(water_mask, raw_pred, 0).astype(np.uint8)
    else:
        safe_water_prob = np.maximum(water_prob, 1e-6)
        model_river_cond = probs[1] / safe_water_prob
        refined_river_cond = (1.0 - jrc_weight) * model_river_cond + jrc_weight * perm_prior

        # 1. High-confidence main river trunk seeds (joint model + JRC posterior)
        river_mask = water_mask & (refined_river_cond >= river_thresh)

        # 2. Connected tributary recovery: lower model_river_cond floor (0.22) over
        #    JRC channel pixels (perm_prior >= 0.16) plus 3x3 morphological closing
        #    bridges 1-pixel confluence necks in coarser decoders (U-Net, DeepLabV3+, FPN).
        tributary_cand = water_mask & (model_river_cond >= 0.22) & (perm_prior >= 0.16)
        raw_river_union = river_mask | tributary_cand
        bridged_river = cv2.morphologyEx(
            raw_river_union.astype(np.uint8),
            cv2.MORPH_CLOSE,
            np.ones((3, 3), dtype=np.uint8),
        )

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bridged_river)
        recovered_river = np.zeros_like(river_mask, dtype=bool)
        for i in range(1, num_labels):
            comp = (labels == i) & raw_river_union
            if not np.any(comp):
                continue
            has_core_seed = np.any(river_mask[comp])
            is_standalone_channel = (
                int(np.sum(comp)) >= 60
                and float(np.mean(model_river_cond[comp])) >= 0.55
                and float(np.mean(perm_prior[comp])) >= 0.30
            )
            if has_core_seed or is_standalone_channel:
                recovered_river |= comp

        pred = np.zeros_like(raw_pred, dtype=np.uint8)
        pred[water_mask & recovered_river] = 1
        pred[water_mask & (~recovered_river)] = 2

    return clean_mask(pred, min_area=min_area, min_river_area=min_river_area)


def run_sentinel_inference(
    model,
    tensor,
    device,
    perm_prior=None,
    jrc_weight=0.65,
    river_thresh=0.60,
    water_thresh=0.55,
    dry_land_veto=None,
    use_tta=True,
    min_river_area=None,
):
    with torch.no_grad():
        _ = model(tensor)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        p1 = F.softmax(model(tensor), dim=1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if use_tta:
            p2 = torch.flip(F.softmax(model(torch.flip(tensor, dims=[3])), dim=1), dims=[3])
            p3 = torch.flip(F.softmax(model(torch.flip(tensor, dims=[2])), dim=1), dims=[2])
            probs = ((p1 + p2 + p3) / 3.0).squeeze(0).cpu().numpy()
        else:
            probs = p1.squeeze(0).cpu().numpy()

    pred = disaggregate_water_with_prior(
        probs,
        perm_prior=perm_prior,
        jrc_weight=jrc_weight,
        river_thresh=river_thresh,
        water_thresh=water_thresh,
        dry_land_veto=dry_land_veto,
        min_area=9,
        min_river_area=min_river_area,
    )

    water_prob_map = probs[1] + probs[2]
    water_px = pred > 0
    water_conf = float(np.mean(water_prob_map[water_px]) * 100.0) if np.any(water_px) else float(np.mean(np.max(probs, axis=0)) * 100.0)
    return pred, water_conf, latency_ms


# ==============================================================================
# 3. MODEL LOADER (SMP BASELINES + PNet++) & METRIC HELPERS
# ==============================================================================
def load_any_model(spec, device):
    ckpt_path = os.path.join(BASE_DIR, spec["ckpt"])
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint missing: {ckpt_path}")

    if spec["is_pnet"]:
        model = PNetPlusPlus(num_classes=NUM_CLASSES, base_ch=32).to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        mean = np.array(ckpt["mean"], dtype=np.float32).reshape(1, 1, 6)
        std = np.array(ckpt["std"], dtype=np.float32).reshape(1, 1, 6)
        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        return model, params_m, (mean, std)

    model = spec["builder"](
        encoder_name=ENCODER_NAME,
        encoder_weights=None,
        in_channels=spec["in_channels"],
        classes=NUM_CLASSES,
    ).to(device)

    try:
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]

    model.load_state_dict(state)
    model.eval()
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    return model, params_m, None


def compute_stats(mask, lat, zoom):
    """Exact row-by-row Web Mercator pixel area integration."""
    _, cy = latlon_to_pixel(lat, 0.0, zoom)
    y0 = int(round(cy)) - 128
    total_pixels_world = 256.0 * (2.0 ** zoom)

    rows = y0 + np.arange(256, dtype=np.float64) + 0.5
    lat_rows = np.arctan(np.sinh(math.pi * (1.0 - 2.0 * rows / total_pixels_world)))
    meters_per_px_rows = (156543.03392 * np.cos(lat_rows)) / (2.0 ** zoom)
    px_area_km2_rows = ((meters_per_px_rows ** 2) / 1e6)[:, None]

    land_pct = float(np.mean(mask == 0) * 100.0)
    river_pct = float(np.mean(mask == 1) * 100.0)
    flood_pct = float(np.mean(mask == 2) * 100.0)

    land_km2 = float(np.sum((mask == 0) * px_area_km2_rows))
    river_km2 = float(np.sum((mask == 1) * px_area_km2_rows))
    flood_km2 = float(np.sum((mask == 2) * px_area_km2_rows))
    return {
        "land_pct": land_pct,
        "river_pct": river_pct,
        "flood_pct": flood_pct,
        "land_km2": land_km2,
        "river_km2": river_km2,
        "flood_km2": flood_km2,
    }


def compute_water_iou(pred_a, pred_b):
    wa = pred_a > 0
    wb = pred_b > 0
    union = np.logical_or(wa, wb).sum()
    if union == 0:
        return 100.0
    inter = np.logical_and(wa, wb).sum()
    return float((inter / union) * 100.0)


def make_unified_overlay(base_rgb_float, mask):
    """Unified thesis color scheme: Blue = Permanent River (1), Yellow = Seasonal Flood (2)."""
    overlay = base_rgb_float.copy()
    river_mask = mask == 1
    flood_mask = mask == 2

    blue = np.array([0.05, 0.35, 0.95], dtype=np.float32)
    yellow = np.array([0.98, 0.85, 0.10], dtype=np.float32)

    overlay[river_mask] = 0.25 * overlay[river_mask] + 0.75 * blue
    overlay[flood_mask] = 0.25 * overlay[flood_mask] + 0.75 * yellow
    return np.clip(overlay, 0.0, 1.0)


def make_raw_mask_rgb(mask):
    canvas = np.full((256, 256, 3), (0.08, 0.09, 0.11), dtype=np.float32)
    canvas[mask == 1] = (0.05, 0.35, 0.95)
    canvas[mask == 2] = (0.98, 0.85, 0.10)
    return canvas


def write_figure_safe(fig, out_path, dpi):
    ext = os.path.splitext(out_path)[1].lstrip(".").lower()
    fmt = "jpeg" if ext in ("jpg", "jpeg") else "png"
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    with open(out_path, "wb") as f:
        f.write(buf.getvalue())


# ==============================================================================
# 4. OUTPUT 1: 14-BOX (2x7) SIDE-BY-SIDE CENTRAL GRID -> central_result/
# ==============================================================================
def save_central_grid(static_rgb_float, chip, results, lat, lon, start_date, end_date, zoom, out_path):
    s2_rgb = np.clip(chip[:, :, :3] * 3.2, 0.0, 1.0)
    false_nir = np.clip(np.stack([chip[:, :, 3], chip[:, :, 0], chip[:, :, 1]], axis=-1) * 2.8, 0.0, 1.0)
    sar_vv = np.clip(chip[:, :, 4], 0.0, 1.0)
    sar_vh = np.clip(chip[:, :, 5], 0.0, 1.0)

    rgb_res = next((r for r in results if r["key"] == "rgb_unetpp"), results[0])
    pnet_res = next((r for r in results if r["key"] == "pnet_pp"), results[2])
    raw_rgb_mask = make_raw_mask_rgb(rgb_res["mask"])
    raw_pnet_mask = make_raw_mask_rgb(pnet_res["mask"])

    fig, axes = plt.subplots(2, 7, figsize=(28, 9.0), facecolor="#16181d")

    row1_panels = [
        (static_rgb_float, "1. Static RGB Basemap\n(Input to 3-Ch U-Net++)", None),
        (s2_rgb, "2. Sentinel-2 True RGB\n(B4, B3, B2 Silt/Haze)", None),
        (false_nir, "3. False-Color NIR\n(B8, B4, B3 Water=Black)", None),
        (sar_vv, "4. Sentinel-1 SAR VV\n(All-Weather C-Band)", "gray"),
        (sar_vh, "5. Sentinel-1 SAR VH\n(Cross-Pol Backscatter)", "gray"),
        (raw_rgb_mask, "6. 3-Ch Raw Mask\n(RGB Baseline Class Map)", None),
        (raw_pnet_mask, "7. PNet++ Raw Mask\n(Proposed Class Map)", None),
    ]

    for col_idx, (img, title, cmap) in enumerate(row1_panels):
        ax = axes[0, col_idx]
        ax.imshow(img, cmap=cmap)
        title_col = "#ffd54f" if col_idx == 6 else "white"
        ax.set_title(title, color=title_col, fontsize=9.6, fontweight="bold", loc="left", pad=6)
        ax.axis("off")

    legend_handles = [
        Patch(facecolor=(0.08, 0.09, 0.11), edgecolor="white", label="Land (0)"),
        Patch(facecolor=(0.05, 0.35, 0.95), edgecolor="white", label="River (1)"),
        Patch(facecolor=(0.98, 0.85, 0.10), edgecolor="white", label="Flood (2)"),
    ]
    axes[0, 6].legend(
        handles=legend_handles,
        loc="lower right",
        fontsize=8,
        framealpha=0.88,
        facecolor="#1f232b",
        edgecolor="white",
        labelcolor="white",
    )

    for col_idx, res in enumerate(results):
        ax = axes[1, col_idx]
        base_img = static_rgb_float if res["in_channels"] == 3 else s2_rgb
        overlay = make_unified_overlay(base_img, res["mask"])
        st = res["stats"]

        panel_num = col_idx + 8
        is_proposed = res["key"] == "pnet_pp"
        title_color = "#ffd54f" if is_proposed else "white"
        title = (
            f"{panel_num}. {res['label']}\n"
            f"River: {st['river_pct']:.1f}% ({st['river_km2']:.2f} km²) | "
            f"Flood: {st['flood_pct']:.1f}% ({st['flood_km2']:.2f} km²)"
        )
        ax.imshow(overlay)
        ax.set_title(title, color=title_color, fontsize=9.0, fontweight="bold", loc="left", pad=6)
        ax.axis("off")

        if is_proposed:
            for spine in ax.spines.values():
                spine.set_edgecolor("#ffd54f")
                spine.set_linewidth(2.5)
                spine.set_visible(True)

    footer = (
        f"CENTRAL 7-ARCHITECTURE HAOR BENCHMARK  |  Lat: {lat:.4f}, Lon: {lon:.4f} (Zoom {zoom})  |  "
        f"Sentinel Window: {start_date} to {end_date}  |  Baselines: EfficientNet-B3 vs. Ours: PNet++ ({pnet_res['params_m']:.2f}M)"
    )
    fig.text(0.01, 0.012, footer, color="#e0e6f0", fontsize=10.5, fontweight="bold")
    plt.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.055, wspace=0.05, hspace=0.16)
    write_figure_safe(fig, out_path, dpi=200)


# ==============================================================================
# 5. OUTPUT 2: 7-PIPELINE BENCHMARK GRAPH & CSV -> central_benchmark/
# ==============================================================================
def save_central_benchmark(results, lat, lon, start_date, end_date, zoom, png_path, csv_path):
    labels = [r["short"] for r in results]
    x = np.arange(len(results))

    river_km2 = [r["stats"]["river_km2"] for r in results]
    flood_km2 = [r["stats"]["flood_km2"] for r in results]
    total_water_km2 = [r["stats"]["river_km2"] + r["stats"]["flood_km2"] for r in results]
    confidences = [r["water_conf"] for r in results]
    agreements = [r["iou_vs_pnet"] for r in results]
    latencies = [r["latency_ms"] for r in results]
    params = [r["params_m"] for r in results]

    fig, axes = plt.subplots(1, 3, figsize=(21.5, 6.4), facecolor="white")

    ax1 = axes[0]
    w = 0.36
    b_riv = ax1.bar(x - w / 2, river_km2, w, label="Permanent River (km²)", color="#1976d2")
    b_fld = ax1.bar(x + w / 2, flood_km2, w, label="Seasonal Flood (km²)", color="#fbc02d", edgecolor="#555555", linewidth=0.6)

    for bar in b_riv:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.03, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for bar in b_fld:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.03, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.4, fontweight="bold")
    ax1.set_ylabel("Detected Area (km²)", fontsize=10, fontweight="bold")
    ax1.set_title("(a) Predicted River vs. Flood Extent (km²)", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, max(max(river_km2 + flood_km2, default=1.0) * 1.25, 0.5))
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right", fontsize=8.5)

    ax2 = axes[1]
    b_conf = ax2.bar(x - w / 2, confidences, w, label="Mean Water Confidence (%)", color="#2e7d32")
    b_agr = ax2.bar(x + w / 2, agreements, w, label="Water IoU vs. PNet++ (Ours) (%)", color="#7b1fa2")

    for bar in b_conf:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.3, rotation=90)
    for bar in b_agr:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.3, rotation=90)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.4, fontweight="bold")
    ax2.set_ylabel("Percentage (%)", fontsize=10, fontweight="bold")
    ax2.set_title("(b) Confidence & Spatial Agreement vs. PNet++", fontsize=11, fontweight="bold")
    ax2.set_ylim(0, 120)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right", fontsize=8.2)

    ax3 = axes[2]
    bar_colors = ["#78909c", "#1565c0", "#d32f2f", "#1976d2", "#512da8", "#00796b", "#f57c00"]
    b_lat = ax3.bar(x, latencies, width=0.52, color=bar_colors, edgecolor="black", linewidth=0.7)

    max_lat = max(latencies, default=1.0)
    for i, bar in enumerate(b_lat):
        h = bar.get_height()
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            h + max_lat * 0.02,
            f"{h:.1f} ms\n({params[i]:.2f}M)",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
        )

    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=8.4, fontweight="bold")
    ax3.set_ylabel("GPU Inference Time (ms / tile)", fontsize=10, fontweight="bold")
    ax3.set_title("(c) Pipeline Inference Latency & Model Size", fontsize=11, fontweight="bold")
    ax3.set_ylim(0, max(max_lat * 1.28, 1.0))
    ax3.grid(axis="y", linestyle="--", alpha=0.4)

    suptitle = (
        f"7-Architecture Scene Benchmark  |  Lat: {lat:.4f}, Lon: {lon:.4f} (Zoom {zoom})  |  "
        f"{start_date} to {end_date}"
    )
    fig.suptitle(suptitle, fontsize=12, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    write_figure_safe(fig, png_path, dpi=220)

    with open(csv_path, "w", newline="") as f:
        fieldnames = [
            "Architecture",
            "Checkpoint",
            "Channels",
            "Params_M",
            "Land_pct",
            "River_pct",
            "Flood_pct",
            "River_km2",
            "Flood_km2",
            "Total_Water_km2",
            "Water_Confidence_pct",
            "Water_IoU_vs_PNetPP_pct",
            "Latency_ms",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, r in enumerate(results):
            st = r["stats"]
            writer.writerow({
                "Architecture": r["label"],
                "Checkpoint": r["ckpt"],
                "Channels": r["in_channels"],
                "Params_M": round(r["params_m"], 2),
                "Land_pct": round(st["land_pct"], 2),
                "River_pct": round(st["river_pct"], 2),
                "Flood_pct": round(st["flood_pct"], 2),
                "River_km2": round(st["river_km2"], 4),
                "Flood_km2": round(st["flood_km2"], 4),
                "Total_Water_km2": round(total_water_km2[idx], 4),
                "Water_Confidence_pct": round(r["water_conf"], 2),
                "Water_IoU_vs_PNetPP_pct": round(r["iou_vs_pnet"], 2),
                "Latency_ms": round(r["latency_ms"], 2),
            })


# ==============================================================================
# 6. CLI & CENTRAL EXECUTION
# ==============================================================================
def parse_coordinates(args):
    if args.coords:
        parts = [p.strip() for p in args.coords.replace(";", ",").split(",") if p.strip()]
        if len(parts) != 2:
            raise ValueError("Invalid --coords format. Expected: --coords 24.6982,91.9309")
        return float(parts[0]), float(parts[1])

    if (args.lat is None) ^ (args.lon is None):
        raise ValueError("Please provide both --lat and --lon together (or use --coords LAT,LON).")

    if args.lat is not None and args.lon is not None:
        return args.lat, args.lon

    return round(random.uniform(HAOR_LAT_MIN, HAOR_LAT_MAX), 4), round(random.uniform(HAOR_LON_MIN, HAOR_LON_MAX), 4)


def main():
    default_start, default_end = random.choice(DEFAULT_WINDOWS)

    parser = argparse.ArgumentParser(description="Central 7-Architecture Haor Flood Inference & Benchmark")
    parser.add_argument("--lat", type=float, default=None, help="Center Latitude")
    parser.add_argument("--lon", type=float, default=None, help="Center Longitude")
    parser.add_argument("--coords", type=str, default=None, help="Comma-separated 'lat,lon'")
    parser.add_argument("--start", type=str, default=default_start, help="Sentinel start date (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default=default_end, help="Sentinel end date (YYYY-MM-DD)")
    parser.add_argument("--zoom", type=int, default=13, help="Matched Web Mercator zoom level (default: 13)")
    parser.add_argument("--source", type=str, choices=["google", "arcgis"], default="google", help="Static RGB provider")
    parser.add_argument("--pnet-tier", type=str, choices=["tier1_600", "tier2_6000"], default="tier2_6000", help="PNet++ checkpoint tier")
    parser.add_argument("--project", type=str, default=EE_PROJECT, help="Google Earth Engine project ID")
    parser.add_argument("--jrc-weight", type=float, default=0.65, help="JRC hydrological prior weight (default: 0.65)")
    parser.add_argument("--river-thresh", type=float, default=0.60, help="Base river posterior threshold (default: 0.60; PNet++ uses river_thresh + 0.03, EfficientNet-B3 baselines use river_thresh + 0.10)")
    parser.add_argument("--water-thresh", type=float, default=0.55, help="Base water confidence gate (default: 0.55; PNet++ uses water_thresh + 0.07)")
    parser.add_argument("--force-dehaze", action="store_true", help="Force dehazing on static RGB basemap")
    parser.add_argument("--no-dehaze", action="store_true", help="Disable auto-dehazing on static RGB basemap")
    parser.add_argument("--no-tta", action="store_true", help="Disable flip test-time augmentation on 6-channel models")
    parser.add_argument("--no-dry-veto", action="store_true", help="Disable physical dry-land optical/SAR veto")
    parser.add_argument("--no-jrc", action="store_true", help="Disable JRC hydrological permanence prior")
    parser.add_argument("--rgb-argmax", action="store_true", help="Use raw argmax instead of probability thresholds on 3-Ch RGB model")
    args = parser.parse_args()

    lat, lon = parse_coordinates(args)
    os.makedirs(CENTRAL_RESULT_DIR, exist_ok=True)
    os.makedirs(CENTRAL_BENCH_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Central 7-Architecture Benchmark on {device} | Lat: {lat:.4f}, Lon: {lon:.4f} (Zoom {args.zoom})")
    print(f"Sentinel Window: {args.start} to {args.end}")

    static_bgr_raw = fetch_static_rgb_tile(lat, lon, args.zoom, source=args.source)
    static_bgr, was_dehazed = auto_dehaze_bgr(static_bgr_raw, force=args.force_dehaze, disable=args.no_dehaze)
    if was_dehazed:
        print("Applied automatic haze removal to static RGB basemap.")
    static_rgb_float = cv2.cvtColor(static_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb_tensor = preprocess_rgb(static_bgr)

    chip = fetch_sentinel_stack(lat, lon, args.start, args.end, args.project, args.zoom)
    jrc_weight = 0.0 if args.no_jrc else args.jrc_weight
    river_thresh = args.river_thresh
    water_thresh = args.water_thresh
    use_tta = not args.no_tta

    perm_prior = None if jrc_weight <= 0.0 else fetch_jrc_permanence_prior(lat, lon, args.project, args.zoom)
    dry_land_veto = None if args.no_dry_veto else compute_dry_land_veto(chip)
    s6_tensor = torch.from_numpy(chip.transpose(2, 0, 1)).unsqueeze(0).to(device)

    specs = build_pipeline_specs(pnet_tier=args.pnet_tier)
    results = []

    for spec in specs:
        model, params_m, norm_stats = load_any_model(spec, device)
        if spec["in_channels"] == 3:
            pred, water_conf, latency_ms = run_rgb_inference(
                model,
                rgb_tensor,
                device,
                use_argmax=args.rgb_argmax,
            )
        elif spec["is_pnet"]:
            mean, std = norm_stats
            norm_chip = np.clip((chip - mean) / std, -10.0, 10.0)
            pnet_tensor = torch.from_numpy(norm_chip.transpose(2, 0, 1)).unsqueeze(0).to(device)
            pred, water_conf, latency_ms = run_sentinel_inference(
                model,
                pnet_tensor,
                device,
                perm_prior=perm_prior,
                jrc_weight=jrc_weight,
                river_thresh=min(0.95, river_thresh + 0.03),
                water_thresh=min(0.90, water_thresh + 0.07),
                dry_land_veto=dry_land_veto,
                use_tta=use_tta,
                min_river_area=25,
            )
        else:
            pred, water_conf, latency_ms = run_sentinel_inference(
                model,
                s6_tensor,
                device,
                perm_prior=perm_prior,
                jrc_weight=jrc_weight,
                river_thresh=min(0.95, river_thresh + 0.10),
                water_thresh=water_thresh,
                dry_land_veto=dry_land_veto,
                use_tta=use_tta,
            )

        stats = compute_stats(pred, lat, args.zoom)
        results.append({
            "key": spec["key"],
            "short": spec["short"],
            "label": spec["label"],
            "ckpt": spec["ckpt"],
            "in_channels": spec["in_channels"],
            "params_m": params_m,
            "mask": pred,
            "stats": stats,
            "water_conf": water_conf,
            "latency_ms": latency_ms,
        })
        print(
            f"  [{spec['label']:<25}] River: {stats['river_pct']:5.1f}% ({stats['river_km2']:.2f} km2) | "
            f"Flood: {stats['flood_pct']:5.1f}% ({stats['flood_km2']:.2f} km2) | {latency_ms:5.1f} ms"
        )

    pnet_mask = next((r["mask"] for r in results if r["key"] == "pnet_pp"), results[0]["mask"])
    for r in results:
        r["iou_vs_pnet"] = compute_water_iou(r["mask"], pnet_mask)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"lat{lat:.4f}_lon{lon:.4f}_{args.start}_to_{args.end}_z{args.zoom}_{stamp}"
    grid_path = os.path.join(CENTRAL_RESULT_DIR, f"central_grid_{stem}.jpg")
    bench_png_path = os.path.join(CENTRAL_BENCH_DIR, f"central_bench_{stem}.png")
    bench_csv_path = os.path.join(CENTRAL_BENCH_DIR, f"central_bench_{stem}.csv")

    save_central_grid(static_rgb_float, chip, results, lat, lon, args.start, args.end, args.zoom, grid_path)
    save_central_benchmark(results, lat, lon, args.start, args.end, args.zoom, bench_png_path, bench_csv_path)

    print(f"\nSaved 14-panel grid  -> {grid_path}")
    print(f"Saved benchmark plot -> {bench_png_path}")
    print(f"Saved benchmark CSV  -> {bench_csv_path}")


if __name__ == "__main__":
    main()
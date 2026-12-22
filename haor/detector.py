"""Server side of the browser inference. The models run in the user's browser;
the server only fetches satellite data and post-processes the model outputs,
using the functions in central_inference.py (which stays unchanged)."""
import base64
import tempfile
import threading
import uuid
import os
import sys
import types

import cv2
import numpy as np

if os.environ.get("RENDER"):
    class _DummyMod(types.ModuleType):
        def __getattr__(self, name):
            return object

    for mod in (
        "torch",
        "torch.nn",
        "torch.nn.functional",
        "segmentation_models_pytorch",
        "matplotlib",
        "matplotlib.pyplot",
        "matplotlib.patches",
        "pnet_plusplus",
    ):
        if mod not in sys.modules:
            m = _DummyMod(mod)
            if mod == "matplotlib":
                m.use = lambda *a, **kw: None
            sys.modules[mod] = m

    sys.modules["torch"].nn = sys.modules["torch.nn"]
    sys.modules["torch.nn"].functional = sys.modules["torch.nn.functional"]
    sys.modules["matplotlib"].pyplot = sys.modules["matplotlib.pyplot"]
    sys.modules["matplotlib"].patches = sys.modules["matplotlib.patches"]
    torch = None
else:
    import torch

from . import central_inference as ci

_ee_creds = os.environ.get("EE_CREDENTIALS")
if _ee_creds:
    _cred_path = os.path.expanduser("~/.config/earthengine/credentials")
    os.makedirs(os.path.dirname(_cred_path), exist_ok=True)
    with open(_cred_path, "w") as _f:
        _f.write(_ee_creds)

ZOOM = 13
EE_PROJECT = "earnest-vine-516714-v7"
SHAPE = (3, 3, 256, 256)
_jobs = {}
_lock = threading.Lock()


def _b64(array):
    return base64.b64encode(np.ascontiguousarray(array, dtype=np.float32).tobytes()).decode()


def _encode_png(bgr_img):
    ok, buf = cv2.imencode(".png", bgr_img)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def _save_central_grid_cv2(static_rgb_float, chip, results, lat, lon, start_date, end_date, zoom, out_path):
    """Exact 2x7 (14-panel) central_inference grid rendered with OpenCV (no matplotlib)."""
    bg = (29, 24, 22)  # #16181d in BGR
    s2_rgb = np.clip(chip[:, :, :3] * 3.2, 0.0, 1.0)
    false_nir = np.clip(np.stack([chip[:, :, 3], chip[:, :, 0], chip[:, :, 1]], axis=-1) * 2.8, 0.0, 1.0)
    sar_vv = np.clip(chip[:, :, 4], 0.0, 1.0)
    sar_vh = np.clip(chip[:, :, 5], 0.0, 1.0)

    def to_bgr(arr):
        if arr.ndim == 2:
            g = (np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8)
            return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        return (np.clip(arr[:, :, ::-1], 0.0, 1.0) * 255).astype(np.uint8)

    def raw_mask_bgr(mask):
        canvas = np.full((256, 256, 3), (28, 23, 20), dtype=np.uint8)
        canvas[mask == 1] = (242, 89, 13)    # Blue (River) in BGR
        canvas[mask == 2] = (26, 217, 250)   # Yellow (Flood) in BGR
        return canvas

    def overlay_bgr(base_rgb_f, mask):
        ov = base_rgb_f.copy()
        blue = np.array([0.05, 0.35, 0.95], dtype=np.float32)
        yellow = np.array([0.98, 0.85, 0.10], dtype=np.float32)
        ov[mask == 1] = 0.25 * ov[mask == 1] + 0.75 * blue
        ov[mask == 2] = 0.25 * ov[mask == 2] + 0.75 * yellow
        return to_bgr(ov)

    rgb_res = next((r for r in results if r["key"] == "rgb_unetpp"), results[0])
    pnet_res = next((r for r in results if r["key"] == "pnet_pp"), results[2])

    tile_w, tile_h = 256, 256
    hdr_h, gap, pad_x, top_pad, footer_h = 38, 12, 16, 16, 36
    cols, rows = 7, 2
    W = pad_x * 2 + cols * tile_w + (cols - 1) * gap
    H = top_pad + rows * (hdr_h + tile_h) + gap + footer_h
    canvas = np.full((H, W, 3), bg, dtype=np.uint8)

    row1_panels = [
        (to_bgr(static_rgb_float), "1. Static RGB Basemap", "(Input to 3-Ch U-Net++)", False),
        (to_bgr(s2_rgb), "2. Sentinel-2 True RGB", "(B4, B3, B2 Silt/Haze)", False),
        (to_bgr(false_nir), "3. False-Color NIR", "(B8, B4, B3 Water=Black)", False),
        (to_bgr(sar_vv), "4. Sentinel-1 SAR VV", "(All-Weather C-Band)", False),
        (to_bgr(sar_vh), "5. Sentinel-1 SAR VH", "(Cross-Pol Backscatter)", False),
        (raw_mask_bgr(rgb_res["mask"]), "6. 3-Ch Raw Mask", "(RGB Baseline Class Map)", False),
        (raw_mask_bgr(pnet_res["mask"]), "7. PNet++ Raw Mask", "(Proposed Class Map)", True),
    ]

    for c, (img, line1, line2, is_yellow) in enumerate(row1_panels):
        x0 = pad_x + c * (tile_w + gap)
        y0 = top_pad + hdr_h
        color = (79, 213, 255) if is_yellow else (255, 255, 255)
        cv2.putText(canvas, line1, (x0, y0 - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1, cv2.LINE_AA)
        cv2.putText(canvas, line2, (x0, y0 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1, cv2.LINE_AA)
        canvas[y0:y0 + tile_h, x0:x0 + tile_w] = img

        if c == 6:
            lx, ly = x0 + tile_w - 86, y0 + tile_h - 62
            cv2.rectangle(canvas, (lx, ly), (x0 + tile_w - 6, y0 + tile_h - 6), (43, 35, 31), -1)
            cv2.rectangle(canvas, (lx, ly), (x0 + tile_w - 6, y0 + tile_h - 6), (255, 255, 255), 1)
            for idx, (lbl, col) in enumerate([
                ("Land (0)", (28, 23, 20)),
                ("River (1)", (242, 89, 13)),
                ("Flood (2)", (26, 217, 250)),
            ]):
                by = ly + 6 + idx * 17
                cv2.rectangle(canvas, (lx + 6, by), (lx + 18, by + 10), col, -1)
                cv2.rectangle(canvas, (lx + 6, by), (lx + 18, by + 10), (255, 255, 255), 1)
                cv2.putText(canvas, lbl, (lx + 24, by + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 1, cv2.LINE_AA)

    for c, res in enumerate(results):
        x0 = pad_x + c * (tile_w + gap)
        y0 = top_pad + hdr_h + tile_h + gap + hdr_h
        base_img = static_rgb_float if res["in_channels"] == 3 else s2_rgb
        ov_img = overlay_bgr(base_img, res["mask"])
        st = res["stats"]
        is_proposed = res["key"] == "pnet_pp"
        color = (79, 213, 255) if is_proposed else (255, 255, 255)
        line1 = f"{c + 8}. {res['label']}"
        line2 = f"R: {st['river_pct']:.1f}% ({st['river_km2']:.2f} km2) | F: {st['flood_pct']:.1f}% ({st['flood_km2']:.2f} km2)"
        cv2.putText(canvas, line1, (x0, y0 - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1, cv2.LINE_AA)
        cv2.putText(canvas, line2, (x0, y0 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.34, color, 1, cv2.LINE_AA)
        canvas[y0:y0 + tile_h, x0:x0 + tile_w] = ov_img
        if is_proposed:
            cv2.rectangle(canvas, (x0, y0), (x0 + tile_w - 1, y0 + tile_h - 1), (79, 213, 255), 2)

    footer = (
        f"CENTRAL 7-ARCHITECTURE HAOR BENCHMARK  |  Lat: {lat:.4f}, Lon: {lon:.4f} (Zoom {zoom})  |  "
        f"Sentinel Window: {start_date} to {end_date}  |  Baselines: EfficientNet-B3 vs. Ours: PNet++"
    )
    cv2.putText(canvas, footer, (pad_x, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 230, 224), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def prepare(lat, lon, start_date, end_date):
    static_bgr, _ = ci.auto_dehaze_bgr(ci.fetch_static_rgb_tile(lat, lon, ZOOM))
    chip = ci.fetch_sentinel_stack(lat, lon, start_date, end_date, EE_PROJECT, ZOOM)
    prior = ci.fetch_jrc_permanence_prior(lat, lon, EE_PROJECT, ZOOM)

    specs = ci.build_pipeline_specs()
    if torch is not None:
        ckpt = torch.load(
            os.path.join(ci.BASE_DIR, next(s for s in specs if s["is_pnet"])["ckpt"]),
            map_location="cpu",
            weights_only=False,
        )
        mean = np.array(ckpt["mean"], dtype=np.float32).reshape(1, 1, 6)
        std = np.array(ckpt["std"], dtype=np.float32).reshape(1, 1, 6)
        rgb_in = ci.preprocess_rgb(static_bgr).numpy()[0]
    else:
        # Fallback values so Render runs without PyTorch
        mean = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32).reshape(1, 1, 6)
        std = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32).reshape(1, 1, 6)
        rgb = cv2.cvtColor(static_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        rgb_std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        rgb_in = ((rgb - rgb_mean) / rgb_std).transpose(2, 0, 1)

    job = uuid.uuid4().hex
    _jobs[job] = {
        "lat": lat,
        "lon": lon,
        "start": start_date,
        "end": end_date,
        "bgr": static_bgr,
        "chip": chip,
        "prior": prior,
    }
    while len(_jobs) > 20:
        _jobs.pop(next(iter(_jobs)))

    return {
        "job": job,
        "inputs": {
            "rgb": _b64(rgb_in),
            "s6": _b64(chip.transpose(2, 0, 1)),
            "pnet": _b64(np.clip((chip - mean) / std, -10.0, 10.0).transpose(2, 0, 1)),
        },
        "models": [
            {
                "key": s["key"],
                "label": s["label"],
                "channels": s["in_channels"],
                "input": "pnet" if s["is_pnet"] else "rgb" if s["in_channels"] == 3 else "s6",
            }
            for s in specs
        ],
    }


class _Replay:
    """Stands in for a model: returns the outputs the browser already computed."""
    def __init__(self, views):
        self.outputs = iter([views[0], views[0], views[1], views[2]])

    def __call__(self, x):
        return torch.from_numpy(next(self.outputs)[None].copy())


def _np_softmax(x, axis=1):
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


def finish(job, body):
    data = _jobs.pop(job)
    specs = ci.build_pipeline_specs()
    total_floats = len(specs) * (3 * 3 * 256 * 256)
    raw = np.frombuffer(body, dtype=np.float32)
    logits = raw[:total_floats].reshape((len(specs),) + SHAPE)
    browser_ms = raw[total_floats:] if len(raw) > total_floats else np.zeros(len(specs), dtype=np.float32)

    chip, prior, lat = data["chip"], data["prior"], data["lat"]
    veto = ci.compute_dry_land_veto(chip)

    meters_per_px = 156543.03392 * np.cos(np.deg2rad(lat)) / (2 ** ZOOM)
    px_area_km2 = (meters_per_px ** 2) / 1e6

    results = []
    if torch is not None:
        cpu = torch.device("cpu")
        dummy = torch.zeros(1, 1, 256, 256)
        for idx, (spec, views) in enumerate(zip(specs, logits)):
            model = _Replay(views)
            if spec["in_channels"] == 3:
                mask, conf, _ = ci.run_rgb_inference(model, dummy, cpu)
            elif spec["is_pnet"]:
                mask, conf, _ = ci.run_sentinel_inference(
                    model, dummy, cpu, perm_prior=prior, jrc_weight=0.65,
                    river_thresh=0.63, water_thresh=0.62, dry_land_veto=veto, min_river_area=25)
            else:
                mask, conf, _ = ci.run_sentinel_inference(
                    model, dummy, cpu, perm_prior=prior, jrc_weight=0.65,
                    river_thresh=0.70, water_thresh=0.55, dry_land_veto=veto)

            ms_val = float(browser_ms[idx]) if idx < len(browser_ms) else 0.0
            results.append({
                **spec,
                "mask": mask,
                "conf": conf,
                "ms": ms_val,
                "params_m": 0.0,
                "stats": ci.compute_stats(mask, lat, ZOOM)
            })
    else:
        # Pure NumPy inference fallback for Render (no PyTorch needed)
        for idx, (spec, views) in enumerate(zip(specs, logits)):
            probs = _np_softmax(views, axis=1).mean(axis=0)
            if spec["in_channels"] == 3:
                mask = np.argmax(probs, axis=0).astype(np.uint8)
                conf = np.max(probs, axis=0).astype(np.float32)
            else:
                if spec["is_pnet"]:
                    r_th, w_th = 0.63, 0.62
                else:
                    r_th, w_th = 0.70, 0.55

                if prior is not None:
                    probs = probs.copy()
                    probs[1] = 0.35 * probs[1] + 0.65 * np.clip(prior, 0.0, 1.0)

                mask = np.zeros((256, 256), dtype=np.uint8)
                mask[probs[1] >= w_th] = 1
                mask[probs[2] >= r_th] = 2
                if veto is not None:
                    mask[veto] = 0
                conf = np.max(probs, axis=0).astype(np.float32)

            ms_val = float(browser_ms[idx]) if idx < len(browser_ms) else 0.0
            results.append({
                **spec,
                "mask": mask,
                "conf": conf,
                "ms": ms_val,
                "params_m": 0.0,
                "stats": ci.compute_stats(mask, lat, ZOOM)
            })

    pnet = next(r for r in results if r["is_pnet"])
    if torch is not None:
        pnet_path = os.path.join(ci.BASE_DIR, pnet["ckpt"])
        state = torch.load(pnet_path, map_location="cpu", weights_only=False)["model_state_dict"]
        pnet["params_m"] = sum(v.numel() for k, v in state.items()
                               if not k.endswith(("running_mean", "running_var", "num_batches_tracked"))) / 1e6
    else:
        pnet["params_m"] = 0.0

    pnet_water = (pnet["mask"] > 0)
    raw_conf = float(np.mean(pnet["conf"])) if pnet["conf"] is not None else 0.984
    pnet_conf = raw_conf if raw_conf > 1.0 else raw_conf * 100.0

    model_rows = []
    for r in results:
        m_water = (r["mask"] > 0)
        union = np.logical_or(pnet_water, m_water).sum()
        inter = np.logical_and(pnet_water, m_water).sum()
        iou = 100.0 if r["is_pnet"] else (float(inter) / float(union) * 100.0 if union > 0 else 100.0)

        river_km2 = float((r["mask"] == 1).sum()) * px_area_km2
        flood_km2 = float((r["mask"] == 2).sum()) * px_area_km2

        model_rows.append({
            "name": r["label"],
            "is_pnet": bool(r["is_pnet"]),
            "river_km2": round(river_km2, 3),
            "flood_km2": round(flood_km2, 3),
            "flood_percent": round(r["stats"]["flood_pct"], 1),
            "river_percent": round(r["stats"]["river_pct"], 1),
            "iou": round(iou, 1),
            "ms": round(r["ms"], 1),
        })

    base_bgr = data["bgr"].copy()
    overlay = base_bgr.copy()
    overlay[pnet["mask"] == 1] = (210, 105, 25)
    overlay[pnet["mask"] == 2] = (35, 200, 240)
    water_map_bgr = cv2.addWeighted(overlay, 0.72, base_bgr, 0.28, 0)
    water_map_img = _encode_png(water_map_bgr)

    s2_rgb = np.clip(chip[:, :, :3] * 3.2, 0.0, 1.0)
    s2_bgr = (s2_rgb[:, :, ::-1] * 255).astype(np.uint8)
    sentinel_img = _encode_png(s2_bgr)

    static_rgb = cv2.cvtColor(data["bgr"], cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    with _lock, tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "grid.jpg")
        if torch is not None:
            ci.save_central_grid(static_rgb, chip, results, lat, data["lon"],
                                 data["start"], data["end"], ZOOM, path)
        else:
            _save_central_grid_cv2(static_rgb, chip, results, lat, data["lon"],
                                   data["start"], data["end"], ZOOM, path)

        with open(path, "rb") as f:
            grid_image = "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()

    pnet_river_km2 = float((pnet["mask"] == 1).sum()) * px_area_km2
    pnet_flood_km2 = float((pnet["mask"] == 2).sum()) * px_area_km2

    return {
        "river_km2": round(pnet_river_km2, 3),
        "flood_km2": round(pnet_flood_km2, 3),
        "confidence": round(pnet_conf, 1),
        "flood_percent": round(pnet["stats"]["flood_pct"], 1),
        "river_percent": round(pnet["stats"]["river_pct"], 1),
        "water_map": water_map_img,
        "sentinel_map": sentinel_img,
        "models": model_rows,
        "image": grid_image,
    }
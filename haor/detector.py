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
    class _NeverMatch:
        pass

    class _DummyMod(types.ModuleType):
        def __getattr__(self, name):
            if name == "Tensor":
                return _NeverMatch
            return object

    for mod in (
        "torch",
        "torch.nn",
        "torch.nn.functional",
        "segmentation_models_pytorch",
        "pnet_plusplus",
    ):
        if mod not in sys.modules:
            sys.modules[mod] = _DummyMod(mod)

    sys.modules["torch"].nn = sys.modules["torch.nn"]
    sys.modules["torch.nn"].functional = sys.modules["torch.nn.functional"]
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
        # Exact PNet++ checkpoint MEAN and STD so Render runs without PyTorch
        mean = np.array([
            0.10356291383504868,
            0.11413466930389404,
            0.09213192015886307,
            0.2279282957315445,
            0.6038139462471008,
            0.4424985647201538,
        ], dtype=np.float32).reshape(1, 1, 6)
        std = np.array([
            0.0834977775812149,
            0.0843968391418457,
            0.09233685582876205,
            0.110282763838768,
            0.14932474493980408,
            0.15557943284511566,
        ], dtype=np.float32).reshape(1, 1, 6)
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
            p1 = _np_softmax(views[0], axis=0)
            p2 = _np_softmax(views[1], axis=0)[:, :, ::-1]
            p3 = _np_softmax(views[2], axis=0)[:, ::-1, :]
            probs = (p1 + p2 + p3) / 3.0
            if spec["in_channels"] == 3:
                river_prob = probs[1]
                flood_prob = probs[2]
                water_prob = river_prob + flood_prob
                mask = np.zeros((256, 256), dtype=np.uint8)
                is_water = (
                    (water_prob >= 0.40)
                    | (river_prob >= 0.35)
                    | (flood_prob >= 0.30)
                )
                mask[is_water & (river_prob >= flood_prob)] = 1
                mask[is_water & (flood_prob > river_prob)] = 2
                mask = ci.clean_mask(mask, min_area=15)

                max_probs = np.max(probs, axis=0)
                water_px = mask > 0
                conf = float(np.mean(max_probs[water_px]) * 100.0) if np.any(water_px) else float(np.mean(max_probs) * 100.0)
            else:
                if spec["is_pnet"]:
                    r_th, w_th, min_r = 0.63, 0.62, 25
                else:
                    r_th, w_th, min_r = 0.70, 0.55, None

                mask = ci.disaggregate_water_with_prior(
                    probs,
                    perm_prior=prior,
                    jrc_weight=0.65,
                    river_thresh=r_th,
                    water_thresh=w_th,
                    dry_land_veto=veto,
                    min_area=9,
                    min_river_area=min_r,
                )

                water_prob_map = probs[1] + probs[2]
                water_px = mask > 0
                conf = float(np.mean(water_prob_map[water_px]) * 100.0) if np.any(water_px) else float(np.mean(np.max(probs, axis=0)) * 100.0)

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
        st = r["stats"]

        model_rows.append({
            "name": r["label"],
            "is_pnet": bool(r["is_pnet"]),
            "river_km2": round(st["river_km2"], 3),
            "flood_km2": round(st["flood_km2"], 3),
            "flood_percent": round(st["flood_pct"], 1),
            "river_percent": round(st["river_pct"], 1),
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
        ci.save_central_grid(static_rgb, chip, results, lat, data["lon"],
                             data["start"], data["end"], ZOOM, path)

        with open(path, "rb") as f:
            grid_image = "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()

    pnet_st = pnet["stats"]
    return {
        "river_km2": round(pnet_st["river_km2"], 3),
        "flood_km2": round(pnet_st["flood_km2"], 3),
        "confidence": round(pnet_conf, 1),
        "flood_percent": round(pnet_st["flood_pct"], 1),
        "river_percent": round(pnet_st["river_pct"], 1),
        "water_map": water_map_img,
        "sentinel_map": sentinel_img,
        "models": model_rows,
        "image": grid_image,
    }
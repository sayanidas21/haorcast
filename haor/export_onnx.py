"""Run once: converts the .pth models to ONNX files that a browser can run."""
import os

import torch

import central_inference as ci

OUT = os.path.join(ci.BASE_DIR, "static", "models")
os.makedirs(OUT, exist_ok=True)

for spec in ci.build_pipeline_specs():
    model, _, _ = ci.load_any_model(spec, torch.device("cpu"))
    path = os.path.join(OUT, spec["key"] + ".onnx")
    dummy = torch.zeros(1, spec["in_channels"], 256, 256)
    torch.onnx.export(model, dummy, path, input_names=["x"], output_names=["y"],
                      opset_version=17, dynamo=False)
    print(f"{spec['label']:<26} -> {os.path.getsize(path) / 1e6:.0f} MB")
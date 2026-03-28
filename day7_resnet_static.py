import torch
import torchvision.models as models
import torchvision.transforms as transforms
import warnings
import os
import json
import time
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    quantize_static, quantize_dynamic,
    CalibrationDataReader, QuantType, QuantFormat
)

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# ── Step 1: Load & export FP32 (already done, reuse) ─────────────────────────
print("=" * 50)
print("Step 1: Reusing FP32 ONNX from Day 7")
print("=" * 50)
onnx_fp32_path = "models/resnet18_fp32.onnx"
fp32_size = os.path.getsize(onnx_fp32_path) / 1e6
print(f"FP32 ONNX size: {fp32_size:.1f} MB")

# ── Step 2: Build calibration dataset ────────────────────────────────────────
print("\n" + "=" * 50)
print("Step 2: Build calibration data (100 synthetic images)")
print("=" * 50)

N_CALIB = 100
calib_data = [
    {"input": torch.randn(1, 3, 224, 224).numpy()}
    for _ in range(N_CALIB)
]
print(f"Generated {N_CALIB} calibration samples")

class ResNetCalibReader(CalibrationDataReader):
    def __init__(self, data):
        self.data = data
        self.idx = 0
    def get_next(self):
        if self.idx >= len(self.data):
            return None
        item = self.data[self.idx]
        self.idx += 1
        return item

# ── Step 3: Static INT8 quantization ─────────────────────────────────────────
print("\n" + "=" * 50)
print("Step 3: Static PTQ with calibration (INT8 — Conv + Linear)")
print("=" * 50)

# need preprocessed model for static quant
from onnxruntime.quantization import quant_pre_process
fp32_prep_path = "models/resnet18_fp32_prep.onnx"
quant_pre_process(onnx_fp32_path, fp32_prep_path)

onnx_static_int8_path = "models/resnet18_static_int8.onnx"
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    quantize_static(
        fp32_prep_path,
        onnx_static_int8_path,
        calibration_data_reader=ResNetCalibReader(calib_data),
        quant_format=QuantFormat.QDQ,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QInt8,
    )

static_size = os.path.getsize(onnx_static_int8_path) / 1e6
print(f"Static INT8 size: {static_size:.1f} MB")
print(f"Size reduction:   {(1 - static_size/fp32_size)*100:.1f}%")

# ── Step 4: Latency benchmark ─────────────────────────────────────────────────
print("\n" + "=" * 50)
print("Step 4: Latency benchmark (100 runs)")
print("=" * 50)

sess_fp32   = ort.InferenceSession(onnx_fp32_path,        providers=["CPUExecutionProvider"])
sess_static = ort.InferenceSession(onnx_static_int8_path, providers=["CPUExecutionProvider"])

dummy = torch.randn(1, 3, 224, 224).numpy()
ort_input = {"input": dummy}
RUNS, WARMUP = 100, 10

def bench(session, inputs, name):
    for _ in range(WARMUP):
        session.run(None, inputs)
    times = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        session.run(None, inputs)
        times.append((time.perf_counter() - t0) * 1000)
    mean_ms = sum(times) / len(times)
    std_ms = (sum((t - mean_ms)**2 for t in times) / len(times)) ** 0.5
    print(f"  {name}: {mean_ms:.2f}ms ± {std_ms:.2f}ms")
    return round(mean_ms, 2), round(std_ms, 2)

fp32_mean,   fp32_std   = bench(sess_fp32,   ort_input, "ResNet-18 FP32")
static_mean, static_std = bench(sess_static, ort_input, "ResNet-18 Static INT8")
speedup = fp32_mean / static_mean

# ── Step 5: Agreement on 500 images ──────────────────────────────────────────
print("\n" + "=" * 50)
print("Step 5: Prediction agreement on 500 images")
print("=" * 50)

agree = 0
logit_errors = []
N = 500
for i in range(N):
    img = torch.randn(1, 3, 224, 224).numpy()
    inp = {"input": img}
    out_fp32   = sess_fp32.run(None, inp)[0]
    out_static = sess_static.run(None, inp)[0]
    if np.argmax(out_fp32) == np.argmax(out_static):
        agree += 1
    logit_errors.append(float(np.abs(out_fp32 - out_static).max()))
    if i % 100 == 0:
        print(f"  {i+1}/500 | Agreement: {agree/(i+1)*100:.1f}%")

agreement   = round(agree / N * 100, 2)
mean_logit  = round(float(np.mean(logit_errors)), 4)

# ── Summary ───────────────────────────────────────────────────────────────────
results = {
    "model": "ResNet-18",
    "quantization": "Static PTQ (QDQ INT8, Conv+Linear)",
    "fp32_size_mb":    round(fp32_size, 1),
    "int8_size_mb":    round(static_size, 1),
    "size_reduction_pct": round((1 - static_size/fp32_size)*100, 1),
    "fp32_latency_ms":    fp32_mean,
    "int8_latency_ms":    static_mean,
    "speedup":            round(speedup, 2),
    "prediction_agreement_pct": agreement,
    "mean_logit_error": mean_logit,
}
with open("results/resnet18_static_results.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"\n{'='*50}")
print("FINAL SUMMARY — ResNet-18 Static INT8")
print(f"{'='*50}")
print(f"FP32:        {fp32_size:.1f} MB | {fp32_mean:.2f}ms")
print(f"Static INT8: {static_size:.1f} MB | {static_mean:.2f}ms")
print(f"Speedup:     {speedup:.2f}x faster")
print(f"Size:        {(1 - static_size/fp32_size)*100:.1f}% smaller")
print(f"Agreement:   {agreement}%")
print(f"Logit error: {mean_logit}")
print(f"\nSaved to results/resnet18_static_results.json")

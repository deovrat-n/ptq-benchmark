import torch
import warnings
import os
import json
import time
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

print("=" * 50)
print("Step 1: Load model (using optimum for clean ONNX export)")
print("=" * 50)

# Use optimum — Hugging Face's official ONNX export library
# Works perfectly with Transformers 5.x
import subprocess
subprocess.run(["pip", "install", "optimum[onnxruntime]", "--break-system-packages", "-q"])

from optimum.onnxruntime import ORTModelForSequenceClassification
from transformers import AutoTokenizer

model_name = "distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = AutoTokenizer.from_pretrained(model_name)

print("\nExporting FP32 → ONNX via optimum...")
onnx_fp32_dir = "models/distilbert_fp32_onnx"
model_onnx = ORTModelForSequenceClassification.from_pretrained(
    model_name,
    export=True,
    provider="CPUExecutionProvider",
)
model_onnx.save_pretrained(onnx_fp32_dir)

onnx_fp32_path = os.path.join(onnx_fp32_dir, "model.onnx")
fp32_size = os.path.getsize(onnx_fp32_path) / 1e6
print(f"FP32 ONNX size: {fp32_size:.1f} MB")

print("\n" + "=" * 50)
print("Step 2: Validate ONNX")
print("=" * 50)
onnx_model = onnx.load(onnx_fp32_path)
onnx.checker.check_model(onnx_model)
print(f"Valid! Opset: {onnx_model.opset_import[0].version}")

print("\n" + "=" * 50)
print("Step 3: FP32 ONNX inference")
print("=" * 50)
sentence = "This movie was absolutely fantastic!"
inputs = tokenizer(sentence, return_tensors="np")

sess_fp32 = ort.InferenceSession(onnx_fp32_path, providers=["CPUExecutionProvider"])
logits_fp32 = sess_fp32.run(["logits"], dict(inputs))[0]
labels = ["NEGATIVE", "POSITIVE"]
pred_fp32 = np.argmax(logits_fp32)
print(f"Prediction: {labels[pred_fp32]} | Logits: {logits_fp32}")

print("\n" + "=" * 50)
print("Step 4: Quantize → INT8")
print("=" * 50)
onnx_int8_path = "models/distilbert_int8.onnx"
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    quantize_dynamic(
        onnx_fp32_path,
        onnx_int8_path,
        weight_type=QuantType.QInt8,
    )
int8_size = os.path.getsize(onnx_int8_path) / 1e6
print(f"INT8 ONNX size: {int8_size:.1f} MB")
print(f"Size reduction: {(1 - int8_size/fp32_size)*100:.1f}%")

print("\n" + "=" * 50)
print("Step 5: INT8 ONNX inference")
print("=" * 50)
sess_int8 = ort.InferenceSession(onnx_int8_path, providers=["CPUExecutionProvider"])
logits_int8 = sess_int8.run(["logits"], dict(inputs))[0]
pred_int8 = np.argmax(logits_int8)
print(f"Prediction: {labels[pred_int8]} | Logits: {logits_int8}")

print("\n" + "=" * 50)
print("Step 6: Latency benchmark (100 runs)")
print("=" * 50)
RUNS = 100
WARMUP = 10

def bench(session, inputs, name):
    for _ in range(WARMUP):
        session.run(["logits"], inputs)
    times = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        session.run(["logits"], inputs)
        times.append((time.perf_counter() - t0) * 1000)
    mean_ms = sum(times) / len(times)
    std_ms = (sum((t - mean_ms)**2 for t in times) / len(times)) ** 0.5
    print(f"  {name}: {mean_ms:.2f}ms ± {std_ms:.2f}ms")
    return round(mean_ms, 2), round(std_ms, 2)

fp32_mean, fp32_std = bench(sess_fp32, dict(inputs), "ONNX FP32")
int8_mean, int8_std = bench(sess_int8, dict(inputs), "ONNX INT8")
speedup = fp32_mean / int8_mean

results = {
    "fp32_size_mb": round(fp32_size, 1),
    "int8_size_mb": round(int8_size, 1),
    "size_reduction_pct": round((1 - int8_size/fp32_size)*100, 1),
    "fp32_latency_ms": fp32_mean,
    "int8_latency_ms": int8_mean,
    "speedup": round(speedup, 2),
    "logit_error": round(abs(float(logits_fp32[0][0]) - float(logits_int8[0][0])), 6),
    "same_prediction": bool(pred_fp32 == pred_int8),
}
with open("results/onnx_results.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"\n{'='*50}")
print("FINAL SUMMARY")
print(f"{'='*50}")
print(f"FP32 ONNX:   {fp32_size:.1f} MB | {fp32_mean:.2f}ms")
print(f"INT8 ONNX:   {int8_size:.1f} MB | {int8_mean:.2f}ms")
print(f"Speedup:     {speedup:.2f}x faster")
print(f"Size:        {(1 - int8_size/fp32_size)*100:.1f}% smaller")
print(f"Logit error: {results['logit_error']}")
print(f"Same pred:   {results['same_prediction']}")
print("\nSaved to results/onnx_results.json")

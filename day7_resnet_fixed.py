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
from onnxruntime.quantization import quantize_dynamic, QuantType

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

print("=" * 50)
print("Step 1: Load ResNet-18")
print("=" * 50)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    model_fp32 = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model_fp32.eval()
print(f"Loaded! Params: {sum(p.numel() for p in model_fp32.parameters()):,}")

print("\n" + "=" * 50)
print("Step 2: Export FP32 → ONNX")
print("=" * 50)
dummy_input = torch.randn(1, 3, 224, 224)
onnx_fp32_path = "models/resnet18_fp32.onnx"
with torch.no_grad():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            model_fp32, dummy_input, onnx_fp32_path,
            input_names=["input"], output_names=["logits"],
            dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
            opset_version=12, do_constant_folding=True, dynamo=False,
        )
fp32_size = os.path.getsize(onnx_fp32_path) / 1e6
print(f"FP32 ONNX size: {fp32_size:.1f} MB")

print("\n" + "=" * 50)
print("Step 3: Quantize → INT8 (dynamic, Linear layers only)")
print("=" * 50)
onnx_int8_path = "models/resnet18_int8.onnx"
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    quantize_dynamic(
        onnx_fp32_path, onnx_int8_path,
        weight_type=QuantType.QInt8,
        # only quantize Gemm/MatMul — skip Conv layers for CNNs
        op_types_to_quantize=["Gemm", "MatMul"],
    )
int8_size = os.path.getsize(onnx_int8_path) / 1e6
print(f"INT8 ONNX size: {int8_size:.1f} MB")
print(f"Size reduction: {(1 - int8_size/fp32_size)*100:.1f}%")

print("\n" + "=" * 50)
print("Step 4: Latency benchmark (100 runs)")
print("=" * 50)
sess_fp32 = ort.InferenceSession(onnx_fp32_path, providers=["CPUExecutionProvider"])
sess_int8 = ort.InferenceSession(onnx_int8_path, providers=["CPUExecutionProvider"])
RUNS = 100
WARMUP = 10
ort_input = {"input": dummy_input.numpy()}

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

fp32_mean, fp32_std = bench(sess_fp32, ort_input, "ResNet-18 FP32")
int8_mean, int8_std = bench(sess_int8, ort_input, "ResNet-18 INT8")
speedup = fp32_mean / int8_mean

print("\n" + "=" * 50)
print("Step 5: Prediction consistency on 500 synthetic images")
print("=" * 50)
print("Measuring: how often do FP32 and INT8 agree on the same prediction?")
print("(This is the right metric — synthetic images have no ground truth labels)\n")

transform = transforms.Compose([
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

N = 500
agree = 0
logit_errors = []

for i in range(N):
    img = torch.randn(1, 3, 224, 224).numpy()
    inp = {"input": img}
    out_fp32 = sess_fp32.run(["logits"], inp)[0]
    out_int8 = sess_int8.run(["logits"], inp)[0]
    if np.argmax(out_fp32) == np.argmax(out_int8):
        agree += 1
    logit_errors.append(float(np.abs(out_fp32 - out_int8).max()))
    if i % 100 == 0:
        print(f"  {i+1}/500 | Agreement so far: {agree/(i+1)*100:.1f}%")

agreement = round(agree / N * 100, 2)
mean_logit_err = round(np.mean(logit_errors), 4)
print(f"\n  Final agreement: {agreement}%")
print(f"  Mean logit error: {mean_logit_err}")
print(f"  (Agreement = how often INT8 gives same top-1 class as FP32)")

results = {
    "model": "ResNet-18",
    "fp32_onnx_size_mb": round(fp32_size, 1),
    "int8_onnx_size_mb": round(int8_size, 1),
    "size_reduction_pct": round((1 - int8_size/fp32_size)*100, 1),
    "fp32_latency_ms": fp32_mean,
    "int8_latency_ms": int8_mean,
    "speedup": round(speedup, 2),
    "prediction_agreement_pct": agreement,
    "mean_logit_error": mean_logit_err,
    "note": "dynamic PTQ on Gemm/MatMul only — Conv layers kept in FP32 for CNN stability"
}
with open("results/resnet18_results.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"\n{'='*50}")
print("FINAL SUMMARY — ResNet-18")
print(f"{'='*50}")
print(f"FP32 ONNX:   {fp32_size:.1f} MB | {fp32_mean:.2f}ms")
print(f"INT8 ONNX:   {int8_size:.1f} MB | {int8_mean:.2f}ms")
print(f"Speedup:     {speedup:.2f}x")
print(f"Size:        {(1 - int8_size/fp32_size)*100:.1f}% smaller")
print(f"Agreement:   {agreement}% (FP32 vs INT8 top-1 match)")
print(f"Logit error: {mean_logit_err}")
print(f"\nSaved to results/resnet18_results.json")

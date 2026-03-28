import torch
import torchvision.models as models
import torchvision.transforms as transforms
from torchvision.datasets import FakeData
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
print("Step 1: Load ResNet-18 (pretrained FP32)")
print("=" * 50)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    model_fp32 = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model_fp32.eval()

fp32_pt_size = sum(p.numel() * p.element_size() for p in model_fp32.parameters()) / 1e6
print(f"ResNet-18 loaded!")
print(f"FP32 parameter size: {fp32_pt_size:.1f} MB")
print(f"Total parameters: {sum(p.numel() for p in model_fp32.parameters()):,}")

print("\n" + "=" * 50)
print("Step 2: Test FP32 inference on dummy image")
print("=" * 50)
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

dummy_input = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    output_fp32 = model_fp32(dummy_input)

print(f"Output shape: {output_fp32.shape}")
print(f"Top-1 class: {output_fp32.argmax().item()}")
print(f"Top-1 confidence: {torch.softmax(output_fp32, dim=1).max().item()*100:.2f}%")

print("\n" + "=" * 50)
print("Step 3: Export FP32 → ONNX")
print("=" * 50)
onnx_fp32_path = "models/resnet18_fp32.onnx"
with torch.no_grad():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            model_fp32,
            dummy_input,
            onnx_fp32_path,
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={
                "input": {0: "batch_size"},
                "logits": {0: "batch_size"},
            },
            opset_version=12,
            do_constant_folding=True,
            dynamo=False,
        )
fp32_onnx_size = os.path.getsize(onnx_fp32_path) / 1e6
print(f"Exported: {onnx_fp32_path}")
print(f"ONNX FP32 size: {fp32_onnx_size:.1f} MB")

print("\n" + "=" * 50)
print("Step 4: Validate ONNX")
print("=" * 50)
onnx_model = onnx.load(onnx_fp32_path)
onnx.checker.check_model(onnx_model)
print(f"Valid! Opset: {onnx_model.opset_import[0].version}")

print("\n" + "=" * 50)
print("Step 5: Quantize → INT8")
print("=" * 50)
onnx_int8_path = "models/resnet18_int8.onnx"
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    quantize_dynamic(
        onnx_fp32_path,
        onnx_int8_path,
        weight_type=QuantType.QInt8,
    )
int8_onnx_size = os.path.getsize(onnx_int8_path) / 1e6
print(f"Exported: {onnx_int8_path}")
print(f"ONNX INT8 size: {int8_onnx_size:.1f} MB")
print(f"Size reduction: {(1 - int8_onnx_size/fp32_onnx_size)*100:.1f}%")

print("\n" + "=" * 50)
print("Step 6: Verify same prediction FP32 vs INT8")
print("=" * 50)
sess_fp32 = ort.InferenceSession(onnx_fp32_path, providers=["CPUExecutionProvider"])
sess_int8 = ort.InferenceSession(onnx_int8_path, providers=["CPUExecutionProvider"])

ort_input = {"input": dummy_input.numpy()}
logits_fp32 = sess_fp32.run(["logits"], ort_input)[0]
logits_int8 = sess_int8.run(["logits"], ort_input)[0]

pred_fp32 = np.argmax(logits_fp32)
pred_int8 = np.argmax(logits_int8)
logit_error = np.abs(logits_fp32 - logits_int8).max()

print(f"FP32 top-1 class: {pred_fp32}")
print(f"INT8 top-1 class: {pred_int8}")
print(f"Same prediction:  {pred_fp32 == pred_int8}")
print(f"Max logit error:  {logit_error:.6f}")

print("\n" + "=" * 50)
print("Step 7: Latency benchmark (100 runs)")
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

fp32_mean, fp32_std = bench(sess_fp32, ort_input, "ResNet-18 FP32")
int8_mean, int8_std = bench(sess_int8, ort_input, "ResNet-18 INT8")
speedup = fp32_mean / int8_mean

print("\n" + "=" * 50)
print("Step 8: Accuracy on synthetic ImageNet-style data (500 images)")
print("=" * 50)
print("Generating 500 synthetic images...")

fake_dataset = FakeData(
    size=500,
    image_size=(3, 224, 224),
    num_classes=1000,
    transform=transform
)

correct_fp32 = 0
correct_int8 = 0
total = 0

for i, (img, label) in enumerate(fake_dataset):
    img_np = img.unsqueeze(0).numpy()
    inp = {"input": img_np}

    out_fp32 = sess_fp32.run(["logits"], inp)[0]
    out_int8 = sess_int8.run(["logits"], inp)[0]

    if np.argmax(out_fp32) == label:
        correct_fp32 += 1
    if np.argmax(out_int8) == label:
        correct_int8 += 1
    total += 1

    if i % 100 == 0:
        print(f"  {total}/500 | FP32: {correct_fp32/total*100:.1f}% | "
              f"INT8: {correct_int8/total*100:.1f}%")

acc_fp32 = round(correct_fp32 / total * 100, 2)
acc_int8 = round(correct_int8 / total * 100, 2)
acc_drop = round(acc_fp32 - acc_int8, 2)

results = {
    "model": "ResNet-18",
    "fp32_onnx_size_mb": round(fp32_onnx_size, 1),
    "int8_onnx_size_mb": round(int8_onnx_size, 1),
    "size_reduction_pct": round((1 - int8_onnx_size/fp32_onnx_size)*100, 1),
    "fp32_latency_ms": fp32_mean,
    "int8_latency_ms": int8_mean,
    "speedup": round(speedup, 2),
    "fp32_accuracy_pct": acc_fp32,
    "int8_accuracy_pct": acc_int8,
    "accuracy_drop_pct": acc_drop,
    "logit_error": round(float(logit_error), 6),
    "same_prediction_dummy": bool(pred_fp32 == pred_int8),
}
with open("results/resnet18_results.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"\n{'='*50}")
print("FINAL SUMMARY — ResNet-18")
print(f"{'='*50}")
print(f"FP32 ONNX:      {fp32_onnx_size:.1f} MB | {fp32_mean:.2f}ms")
print(f"INT8 ONNX:      {int8_onnx_size:.1f} MB | {int8_mean:.2f}ms")
print(f"Speedup:        {speedup:.2f}x faster")
print(f"Size reduction: {(1 - int8_onnx_size/fp32_onnx_size)*100:.1f}% smaller")
print(f"FP32 accuracy:  {acc_fp32}%")
print(f"INT8 accuracy:  {acc_int8}%")
print(f"Accuracy drop:  {acc_drop}%")
print(f"\nSaved to results/resnet18_results.json")

# PTQ Benchmarking Framework

Post-Training Quantization (PTQ) benchmarking framework for FP32→INT8 conversion
across NLP and Computer Vision models using PyTorch and ONNX Runtime.
All benchmarks run on CPU only — no GPU required.

## Results

### DistilBERT (NLP — Dynamic PTQ)

| Metric | FP32 | INT8 | Delta |
|---|---|---|---|
| Model size | 267.9 MB | 67.3 MB | **74.9% smaller** |
| Latency (single) | 29.59ms | 15.84ms | **1.87× faster** |
| Accuracy (SST-2, 500 samples) | 91.20% | 90.80% | **−0.40%** |
| Logit error | — | 0.031 | negligible |

### ResNet-18 (Computer Vision — Static PTQ with calibration)

| Metric | FP32 | INT8 | Delta |
|---|---|---|---|
| Model size | 46.7 MB | 11.7 MB | **74.9% smaller** |
| Latency (single) | 44.16ms | 58.96ms | 0.75× (see note) |
| Prediction agreement | — | 97.0% | — |

## Key Findings

**Finding 1 — Size reduction is universal (74.9% both models)**
INT8 weights are 4× smaller than FP32 regardless of architecture or hardware.
This is the primary benefit for edge deployment where memory is constrained.

**Finding 2 — Speedup depends on hardware INT8 support**
- DistilBERT (Linear/MatMul heavy): **1.87× faster** — dynamic PTQ works well,
  memory bandwidth reduction directly translates to speedup on AVX2 CPUs.
- ResNet-18 (Conv heavy): **0.75× slower** — static PTQ quantizes Conv layers
  but i5-8250U has no AVX-512 VNNI, so INT8 Conv has no hardware acceleration.

**Finding 3 — This is exactly the Qualcomm NPU value proposition**
Qualcomm's Hexagon NPU has dedicated INT8/INT4 compute units. On Snapdragon,
both DistilBERT and ResNet-18 would show speedup from INT8 — the hardware
bottleneck that limits x86 CPU doesn't exist on NPU. Size reduction (74.9%)
is already achieved and speed would compound on top.

**Finding 4 — Dynamic vs Static PTQ for CNNs**
Dynamic PTQ on ResNet-18 only quantized the final FC layer (3.3% size reduction).
Static PTQ with 100-sample calibration correctly quantized Conv layers too
(74.9% reduction). Architecture matters when choosing quantization strategy.

## Pipeline
```
PyTorch FP32 model
       ↓
torch.onnx.export (opset 12, legacy exporter)
       ↓
ONNX FP32 model → onnx.checker.check_model
       ↓
quantize_dynamic / quantize_static (onnxruntime.quantization)
       ↓
ONNX INT8 model → benchmark latency + accuracy
```

## Scripts

| Script | Purpose |
|---|---|
| `day3_distilbert.py` | Load DistilBERT, apply PyTorch dynamic PTQ, compare sizes |
| `day4_latency.py` | Latency benchmark — 100 runs, warmup, throughput |
| `day5_onnx_export.py` | Export FP32→ONNX, quantize→INT8, ONNX Runtime inference |
| `day6_accuracy.py` | Accuracy on SST-2 (500 samples), batch latency |
| `day7_resnet_fixed.py` | ResNet-18 dynamic PTQ — shows limitation for CNNs |
| `day7_resnet_static.py` | ResNet-18 static PTQ with calibration — correct approach |
| `day8_combined_results.py` | Master summary + matplotlib charts |

## Setup
```bash
pip install torch torchvision transformers onnx onnxruntime \
            optimum[onnxruntime] datasets scikit-learn \
            matplotlib pandas tqdm --break-system-packages
```

## Environment

- CPU: Intel Core i5-8250U @ 1.60GHz
- AVX2: Yes | AVX-512 VNNI: No
- OS: Ubuntu 24.04 (WSL2)
- PyTorch: 2.11.0 | ONNX Runtime: 1.24.4 | Transformers: 5.4.0
- No GPU used

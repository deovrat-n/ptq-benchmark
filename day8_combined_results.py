import json
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

os.makedirs("results", exist_ok=True)

# ── Load all results ──────────────────────────────────────────────────────────
with open("results/onnx_results.json") as f:
    distilbert = json.load(f)
with open("results/resnet18_static_results.json") as f:
    resnet = json.load(f)
with open("results/accuracy_results.json") as f:
    accuracy = json.load(f)

# ── Print master summary ──────────────────────────────────────────────────────
print("=" * 60)
print("MASTER SUMMARY — PTQ Benchmarking Framework")
print("=" * 60)
print(f"\n{'Model':<15} {'Quant':<15} {'Size MB (FP32→INT8)':<24} {'Reduction':<12} {'Speedup':<10} {'Accuracy'}")
print("-" * 90)
print(f"{'DistilBERT':<15} {'Dynamic INT8':<15} "
      f"{distilbert['fp32_size_mb']}→{distilbert['int8_size_mb']} MB{'':<8} "
      f"{distilbert['size_reduction_pct']}%{'':<6} "
      f"{distilbert['speedup']}x{'':<5} "
      f"drop={accuracy['accuracy_drop_pct']}% (SST-2)")
print(f"{'ResNet-18':<15} {'Static INT8':<15} "
      f"{resnet['fp32_size_mb']}→{resnet['int8_size_mb']} MB{'':<8} "
      f"{resnet['size_reduction_pct']}%{'':<6} "
      f"{resnet['speedup']}x{'':<5} "
      f"agree={resnet['prediction_agreement_pct']}%")

print(f"\nKey finding:")
print(f"  DistilBERT (Linear-heavy): INT8 gives 1.87x speedup — memory bandwidth wins")
print(f"  ResNet-18  (Conv-heavy):   INT8 gives 0.75x — no VNNI on i5-8250U")
print(f"  Both models: 74.9% size reduction — universal benefit regardless of HW")
print(f"  On Qualcomm NPU (VNNI+dedicated INT8): both would show speedup")

# ── Generate charts ───────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("PTQ Benchmarking Framework — FP32 vs INT8 ONNX Runtime",
             fontsize=13, fontweight="bold", y=1.02)

colors_fp32 = ["#4C72B0", "#4C72B0"]
colors_int8 = ["#55A868", "#DD8452"]

# Chart 1 — Model size comparison
ax1 = axes[0]
models = ["DistilBERT", "ResNet-18"]
fp32_sizes = [distilbert["fp32_size_mb"], resnet["fp32_size_mb"]]
int8_sizes = [distilbert["int8_size_mb"], resnet["int8_size_mb"]]
x = np.arange(len(models))
w = 0.35
bars1 = ax1.bar(x - w/2, fp32_sizes, w, label="FP32", color="#4C72B0", alpha=0.85)
bars2 = ax1.bar(x + w/2, int8_sizes, w, label="INT8", color="#55A868", alpha=0.85)
ax1.set_title("Model Size (MB)", fontweight="bold")
ax1.set_ylabel("Size (MB)")
ax1.set_xticks(x)
ax1.set_xticklabels(models)
ax1.legend()
for bar in bars1:
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
             f"{bar.get_height():.0f}", ha="center", va="bottom", fontsize=9)
for bar in bars2:
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
             f"{bar.get_height():.0f}", ha="center", va="bottom", fontsize=9)

# Chart 2 — Latency comparison
ax2 = axes[1]
fp32_lats = [distilbert["fp32_latency_ms"], resnet["fp32_latency_ms"]]
int8_lats = [distilbert["int8_latency_ms"], resnet["int8_latency_ms"]]
bars3 = ax2.bar(x - w/2, fp32_lats, w, label="FP32", color="#4C72B0", alpha=0.85)
bars4 = ax2.bar(x + w/2, int8_lats, w, label="INT8", color="#55A868", alpha=0.85)
ax2.set_title("Inference Latency (ms)", fontweight="bold")
ax2.set_ylabel("Latency (ms)")
ax2.set_xticks(x)
ax2.set_xticklabels(models)
ax2.legend()
for bar in bars3:
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=9)
for bar in bars4:
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=9)

# Chart 3 — Size reduction % + speedup
ax3 = axes[2]
reductions = [distilbert["size_reduction_pct"], resnet["size_reduction_pct"]]
speedups = [distilbert["speedup"] * 100, resnet["speedup"] * 100]
bar5 = ax3.bar(x - w/2, reductions, w, label="Size reduction %",
               color="#8172B3", alpha=0.85)
bar6 = ax3.bar(x + w/2, speedups, w, label="Speedup × 100",
               color="#DD8452", alpha=0.85)
ax3.axhline(y=100, color="gray", linestyle="--", linewidth=1,
            label="Speedup = 1.0× (break-even)")
ax3.set_title("Size Reduction % vs Speedup×100", fontweight="bold")
ax3.set_ylabel("%")
ax3.set_xticks(x)
ax3.set_xticklabels(models)
ax3.legend(fontsize=8)
for bar in bar5:
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=9)
for bar in bar6:
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             f"{bar.get_height()/100:.2f}×", ha="center", va="bottom", fontsize=9)

plt.tight_layout()
chart_path = "results/ptq_benchmark_chart.png"
plt.savefig(chart_path, dpi=150, bbox_inches="tight")
print(f"\nChart saved to {chart_path}")

# ── Save master results ───────────────────────────────────────────────────────
master = {
    "distilbert": {**distilbert, "accuracy_drop_pct": accuracy["accuracy_drop_pct"]},
    "resnet18": resnet,
    "hardware": {
        "cpu": "Intel Core i5-8250U @ 1.60GHz",
        "avx2": True,
        "vnni": False,
        "avx512": False,
        "note": "No VNNI — INT8 Conv speedup requires AVX-512 VNNI or dedicated NPU"
    }
}
with open("results/master_results.json", "w") as f:
    json.dump(master, f, indent=2)
print("Master results saved to results/master_results.json")

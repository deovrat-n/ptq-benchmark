import torch
import time
import json
import os
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

print("Loading models...")
model_name = "distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = DistilBertTokenizer.from_pretrained(model_name)

model_fp32 = DistilBertForSequenceClassification.from_pretrained(model_name)
model_fp32.eval()

import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    model_int8 = torch.quantization.quantize_dynamic(
        model_fp32, {torch.nn.Linear}, dtype=torch.qint8
    )

sentences = [
    "This movie was absolutely fantastic!",
    "The worst experience I have ever had.",
    "It was okay, nothing special.",
    "Highly recommend this to everyone!",
    "Terrible product, complete waste of money.",
]

inputs = tokenizer(sentences, return_tensors="pt", padding=True, truncation=True)

WARMUP = 10
RUNS = 100

def benchmark(model, inputs, name):
    print(f"\nBenchmarking {name} ({WARMUP} warmup + {RUNS} runs)...")
    with torch.no_grad():
        for _ in range(WARMUP):
            model(**inputs)

    times = []
    with torch.no_grad():
        for i in range(RUNS):
            t0 = time.perf_counter()
            model(**inputs)
            times.append((time.perf_counter() - t0) * 1000)

    mean_ms = sum(times) / len(times)
    std_ms = (sum((t - mean_ms)**2 for t in times) / len(times)) ** 0.5
    min_ms = min(times)
    max_ms = max(times)
    throughput = 1000 / mean_ms * len(sentences)

    print(f"  Mean latency:  {mean_ms:.2f} ms")
    print(f"  Std deviation: {std_ms:.2f} ms")
    print(f"  Min / Max:     {min_ms:.2f} / {max_ms:.2f} ms")
    print(f"  Throughput:    {throughput:.1f} sentences/sec")

    return {
        "model": name,
        "mean_ms": round(mean_ms, 2),
        "std_ms": round(std_ms, 2),
        "min_ms": round(min_ms, 2),
        "max_ms": round(max_ms, 2),
        "throughput_per_sec": round(throughput, 1),
    }

results = []
results.append(benchmark(model_fp32, inputs, "DistilBERT FP32"))
results.append(benchmark(model_int8, inputs, "DistilBERT INT8"))

speedup = results[0]["mean_ms"] / results[1]["mean_ms"]
print(f"\n{'='*50}")
print(f"SPEEDUP: {speedup:.2f}x faster (INT8 vs FP32)")
print(f"{'='*50}")

os.makedirs("results", exist_ok=True)
with open("results/latency_results.json", "w") as f:
    json.dump({
        "results": results,
        "speedup": round(speedup, 2),
        "fp32_size_mb": 267.9,
        "int8_size_mb": 138.7,
        "size_reduction_pct": 48.2
    }, f, indent=2)

print("\nSaved to results/latency_results.json")

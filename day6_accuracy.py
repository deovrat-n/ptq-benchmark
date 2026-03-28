import os
import json
import time
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer
from datasets import load_dataset

os.makedirs("results", exist_ok=True)

print("=" * 50)
print("Step 1: Load SST-2 dataset (500 samples)")
print("=" * 50)
dataset = load_dataset("sst2", split="validation[:500]")
print(f"Loaded {len(dataset)} samples")
print(f"Example: '{dataset[0]['sentence']}' → {dataset[0]['label']}")

print("\n" + "=" * 50)
print("Step 2: Load tokenizer + ONNX sessions")
print("=" * 50)
tokenizer = AutoTokenizer.from_pretrained(
    "distilbert-base-uncased-finetuned-sst-2-english"
)
sess_fp32 = ort.InferenceSession(
    "models/distilbert_fp32_onnx/model.onnx",
    providers=["CPUExecutionProvider"]
)
sess_int8 = ort.InferenceSession(
    "models/distilbert_int8.onnx",
    providers=["CPUExecutionProvider"]
)
print("Sessions loaded!")

labels_map = {0: "NEGATIVE", 1: "POSITIVE"}
BATCH_SIZE = 16

def run_accuracy(session, dataset, tokenizer, name):
    print(f"\nEvaluating {name} on {len(dataset)} samples...")
    correct = 0
    total = 0
    all_times = []

    sentences = [item["sentence"] for item in dataset]
    true_labels = [item["label"] for item in dataset]

    for i in range(0, len(sentences), BATCH_SIZE):
        batch_sentences = sentences[i:i+BATCH_SIZE]
        batch_labels = true_labels[i:i+BATCH_SIZE]

        inputs = tokenizer(
            batch_sentences,
            return_tensors="np",
            padding=True,
            truncation=True,
            max_length=128,
        )

        t0 = time.perf_counter()
        logits = session.run(["logits"], dict(inputs))[0]
        all_times.append((time.perf_counter() - t0) * 1000)

        preds = np.argmax(logits, axis=1)
        correct += np.sum(preds == np.array(batch_labels))
        total += len(batch_labels)

        if (i // BATCH_SIZE) % 5 == 0:
            print(f"  Progress: {total}/{len(sentences)} | "
                  f"Accuracy so far: {correct/total*100:.2f}%")

    accuracy = correct / total * 100
    mean_batch_ms = sum(all_times) / len(all_times)
    print(f"\n  Final accuracy: {accuracy:.2f}%")
    print(f"  Mean batch latency: {mean_batch_ms:.2f}ms (batch={BATCH_SIZE})")
    return round(accuracy, 2), round(mean_batch_ms, 2)

acc_fp32, lat_fp32 = run_accuracy(sess_fp32, dataset, tokenizer, "FP32 ONNX")
acc_int8, lat_int8 = run_accuracy(sess_int8, dataset, tokenizer, "INT8 ONNX")

acc_drop = acc_fp32 - acc_int8

print(f"\n{'='*50}")
print("ACCURACY SUMMARY")
print(f"{'='*50}")
print(f"FP32 accuracy:   {acc_fp32}%")
print(f"INT8 accuracy:   {acc_int8}%")
print(f"Accuracy drop:   {acc_drop:.2f}%")
print(f"FP32 batch lat:  {lat_fp32}ms")
print(f"INT8 batch lat:  {lat_int8}ms")
print(f"Speedup:         {lat_fp32/lat_int8:.2f}x")

results = {
    "dataset": "SST-2 validation",
    "num_samples": len(dataset),
    "fp32_accuracy_pct": acc_fp32,
    "int8_accuracy_pct": acc_int8,
    "accuracy_drop_pct": round(acc_drop, 2),
    "fp32_batch_latency_ms": lat_fp32,
    "int8_batch_latency_ms": lat_int8,
    "batch_speedup": round(lat_fp32/lat_int8, 2),
}
with open("results/accuracy_results.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"\nSaved to results/accuracy_results.json")

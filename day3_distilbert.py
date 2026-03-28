import torch
import os
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

print("=" * 50)
print("Step 1: Loading DistilBERT (FP32)")
print("=" * 50)

model_name = "distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = DistilBertTokenizer.from_pretrained(model_name)
model_fp32 = DistilBertForSequenceClassification.from_pretrained(model_name)
model_fp32.eval()

print(f"Model loaded!")

# Save FP32 model to measure size
torch.save(model_fp32.state_dict(), "distilbert_fp32.pt")
fp32_size = os.path.getsize("distilbert_fp32.pt") / 1e6
print(f"FP32 model size: {fp32_size:.1f} MB")

print("\n" + "=" * 50)
print("Step 2: Run one inference with FP32")
print("=" * 50)

sentence = "This movie was absolutely fantastic!"
inputs = tokenizer(sentence, return_tensors="pt")

with torch.no_grad():
    outputs = model_fp32(**inputs)

logits = outputs.logits
predicted_class = logits.argmax().item()
labels = ["NEGATIVE", "POSITIVE"]
confidence = torch.softmax(logits, dim=1).max().item()

print(f"Sentence: '{sentence}'")
print(f"Prediction: {labels[predicted_class]} ({confidence*100:.1f}% confidence)")
print(f"Raw logits: {logits}")

print("\n" + "=" * 50)
print("Step 3: Applying INT8 Quantization (PTQ)")
print("=" * 50)

model_int8 = torch.quantization.quantize_dynamic(
    model_fp32,
    {torch.nn.Linear},  # quantize only Linear layers
    dtype=torch.qint8
)

torch.save(model_int8.state_dict(), "distilbert_int8.pt")
int8_size = os.path.getsize("distilbert_int8.pt") / 1e6
print(f"INT8 model size: {int8_size:.1f} MB")
print(f"Size reduction: {(1 - int8_size/fp32_size)*100:.1f}%")
print(f"Size ratio: {fp32_size/int8_size:.2f}x smaller")

print("\n" + "=" * 50)
print("Step 4: Run same inference with INT8")
print("=" * 50)

with torch.no_grad():
    outputs_int8 = model_int8(**inputs)

logits_int8 = outputs_int8.logits
predicted_class_int8 = logits_int8.argmax().item()
confidence_int8 = torch.softmax(logits_int8, dim=1).max().item()

print(f"Sentence: '{sentence}'")
print(f"Prediction: {labels[predicted_class_int8]} ({confidence_int8*100:.1f}% confidence)")
print(f"Raw logits: {logits_int8}")

print("\n" + "=" * 50)
print("Step 5: Comparison Summary")
print("=" * 50)
print(f"FP32 size:     {fp32_size:.1f} MB")
print(f"INT8 size:     {int8_size:.1f} MB")
print(f"Reduction:     {(1 - int8_size/fp32_size)*100:.1f}%")
print(f"FP32 logits:   {logits.numpy()}")
print(f"INT8 logits:   {logits_int8.numpy()}")
print(f"Logit diff:    {(logits - logits_int8).abs().max().item():.6f} (quantization error)")
print(f"Same prediction? {'YES' if predicted_class == predicted_class_int8 else 'NO'}")

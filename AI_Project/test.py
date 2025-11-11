import sys
import pandas as pd
import cloudpickle
from sklearn.metrics import accuracy_score
from datasets import load_dataset

# Load dataset
dataset = load_dataset("andythetechnerd03/AI-human-text", split="test")  # or test/validation
df = dataset.to_pandas()  # Convert to pandas

def load_model(path):
    with open(path, "rb") as f:
        return cloudpickle.load(f)

# Load both models
model_rf = load_model("ai-machine-human-tfidf-rf.pkl")
model_svm = load_model("ai_vs_human_svm.pkl")

# Select columns
X = df["text"]
y_true = df["generated"]

# Predictions
y_pred_rf = model_rf.predict(X)
y_pred_svm = model_svm.predict(X)

# Accuracies
acc_rf = accuracy_score(y_true, y_pred_rf)
acc_svm = accuracy_score(y_true, y_pred_svm)

print("==============================")
print(" Model Comparison on HuggingFace Dataset ")
print("==============================")
print(f"Random Forest Model Accuracy: {acc_rf:.4f}")
print(f"SVM / Logistic Model Accuracy: {acc_svm:.4f}")
print("==============================")

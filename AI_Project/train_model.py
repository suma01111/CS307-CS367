import pandas as pd
import cloudpickle
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

# --- 1. Load Data ---
try:
    df = pd.read_csv("dataset-5000.csv")
    X = df['text']
    y = df['label']
except Exception as e:
    print(f"Error loading or reading the CSV file: {e}")
    print("Please ensure 'dataset-5000.csv' is in the same directory.")
    exit()

print("✅ Data loaded successfully.")
print(f"Dataset size: {len(df)} samples")
print("Class distribution:\n", df['label'].value_counts(normalize=True))

# --- 2. Split Data ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42, 
    stratify=y
)
print(f"\n✅ Data split: {len(X_train)} training and {len(X_test)} test samples.")

# --- 3. Define TF-IDF + Random Forest Pipeline ---
tfidf_vectorizer = TfidfVectorizer(
    stop_words='english',
    ngram_range=(1, 2),   # use both unigrams & bigrams
    min_df=3,             # keep slightly rarer words
    max_df=0.9,           # ignore overly common words
    sublinear_tf=True     # better scaling for long texts
)

random_forest = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    random_state=42,
    class_weight='balanced'  # handle class imbalance
)

model_pipeline = Pipeline([
    ('tfidf', tfidf_vectorizer),
    ('clf', random_forest)
])

print("\n⚙️ Training model...")
model_pipeline.fit(X_train, y_train)
print("✅ Model training complete.")

# --- 4. Cross-validation (optional but recommended) ---
cv_score = cross_val_score(model_pipeline, X, y, cv=5).mean()
print(f"\n📊 5-Fold Cross-Validation Accuracy: {cv_score:.4f}")

# --- 5. Evaluate on Test Set ---
print("\n--- Model Evaluation ---")
y_pred = model_pipeline.predict(X_test)
print(classification_report(y_test, y_pred, target_names=['Human (0)', 'AI (1)']))

# --- 6. Manual Sanity Check ---
print("\n--- Sanity Check Predictions ---")
sample_texts = [
    "I love building projects in Python and Django.",
    "The model generated coherent text using advanced AI algorithms.",
    "Cooking is my favorite stress reliever after long coding sessions.",
    "ChatGPT produced this essay on climate change with amazing fluency."
]
sample_preds = model_pipeline.predict(sample_texts)
for text, pred in zip(sample_texts, sample_preds):
    label = "AI-written" if pred == 1 else "Human-written"
    print(f"{label} → {text[:70]}...")

# --- 7. Save Model ---
output_filename = "ai-machine-human-tfidf-rf.pkl"
with open(output_filename, 'wb') as file:
    cloudpickle.dump(model_pipeline, file)

print(f"\n💾 Successfully trained and saved the model to '{output_filename}'")

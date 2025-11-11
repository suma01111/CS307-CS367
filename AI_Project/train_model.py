import pandas as pd
import cloudpickle
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report

# --- Load Data ---
df = pd.read_csv("dataset-5000.csv")
X = df['text']
y = df['label']

# --- Train-Test Split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# --- Dual TF-IDF: Word + Character ---
word_vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1,3),
    min_df=2,
    max_df=0.95
)

char_vectorizer = TfidfVectorizer(
    analyzer='char_wb',
    ngram_range=(3,6),
    min_df=3
)

combined_features = FeatureUnion([
    ("word_tfidf", word_vectorizer),
    ("char_tfidf", char_vectorizer)
])

model = Pipeline([
    ("features", combined_features),
    ("clf", LinearSVC(class_weight="balanced"))
])

print("\n⚙️ Training improved model...")
model.fit(X_train, y_train)
print("✅ Training complete.")

# --- Cross Validation ---
cv_score = cross_val_score(model, X, y, cv=5).mean()
print(f"\n📊 5-Fold CV Accuracy: {cv_score:.4f}")

# --- Evaluate ---
y_pred = model.predict(X_test)
print("\n--- Evaluation on Test Set ---")
print(classification_report(y_test, y_pred))

# --- Save ---
with open("ai_vs_human_svm.pkl", "wb") as f:
    cloudpickle.dump(model, f)

print("\n💾 Saved improved model as 'ai_vs_human_svm.pkl'")

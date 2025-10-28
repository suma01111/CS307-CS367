import streamlit as st
from PIL import Image
import cloudpickle
import re

# -----------------------------
# ✅ Must be the first Streamlit command
# -----------------------------
st.set_page_config(page_title="AI or Human?", page_icon="🤖", layout="centered")

# -----------------------------
# Load trained model
# -----------------------------
@st.cache_resource
def load_model():
    with open("ai-machine-human-tfidf-rf.pkl", 'rb') as file:
        model = cloudpickle.load(file)
    return model

model = load_model()

# -----------------------------
# Page Header
# -----------------------------
st.markdown("<h1 style='text-align:center;'>🤖 AI or Human? 👩‍💻</h1>", unsafe_allow_html=True)

# -----------------------------
# Cached image loading
# -----------------------------
@st.cache_data
def get_image():
    return Image.open("images/human-vs-ai_orig.png")

img = get_image()
st.image(img, width=480)

# -----------------------------
# Helper functions
# -----------------------------
def clean_text(text):
    """Basic preprocessing to ensure TF-IDF compatibility."""
    text = text.strip()
    text = re.sub(r'\s+', ' ', text)
    return text

def clear_text():
    st.session_state["text"] = ""

def submit():
    user_text = st.session_state.get("text", "").strip()
    if not user_text:
        st.warning("⚠️ Please enter some text first!")
        return

    processed_text = clean_text(user_text)

    # Predict probabilities
    proba = model.predict_proba([processed_text])[0]
    ai_prob = proba[1]
    prediction = 1 if ai_prob > 0.6 else 0  # threshold = 0.6

    ai_confidence = round(ai_prob * 100, 2)
    human_confidence = round(proba[0] * 100, 2)

    # Output
    st.markdown("### 📝 Text Entered:")
    st.write(user_text)

    st.markdown("---")
    if prediction == 1:
        st.markdown(f"### 🤖 **AI-Written Text** (Confidence: {ai_confidence}%)")
    else:
        st.markdown(f"### 👩‍💻 **Human-Written Text** (Confidence: {human_confidence}%)")

    clear_text()

# -----------------------------
# Input & Buttons
# -----------------------------
st.text_area(
    label="Enter text to determine whether it was written by AI or a Human:",
    key="text",
    height=200,
    placeholder="Type or paste your text here..."
)

col1, col2 = st.columns([0.4, 1])
with col1:
    st.button("🚀 Submit", on_click=submit)
with col2:
    st.button("🧹 Clear", on_click=clear_text)

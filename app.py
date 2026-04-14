import streamlit as st
import pickle

import nltk
nltk.download('stopwords')
nltk.download('wordnet')
# -------- LOAD MODEL --------
@st.cache_resource
def load_model():
    with open("pipeline.pkl", "rb") as f:
        model = pickle.load(f)
    return model

model = load_model()

# -------- UI --------
st.set_page_config(page_title="Fake News Detector", layout="centered")

st.title("📰 Fake News Detection App")
st.write("Enter a news headline or article to check if it's REAL or FAKE.")

# -------- INPUT --------
user_input = st.text_area("Enter News Text:")

# -------- PREDICT --------
if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        prediction = model.predict([user_input])[0]

        if hasattr(model, "predict_proba"):
            prob = model.predict_proba([user_input])[0]
            confidence = max(prob)
        else:
            confidence = None

        # -------- OUTPUT --------
        if prediction == 1:
            st.success("✅ This looks like REAL news")
        else:
            st.error("❌ This looks like FAKE news")

        if confidence:
            st.info(f"Confidence: {confidence:.2f}")
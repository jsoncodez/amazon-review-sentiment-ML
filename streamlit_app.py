import streamlit as st
import joblib
from preprocess_text import preprocess

# Load model + vectorizer
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Page config
st.set_page_config(page_title="Sentiment Analyzer", layout="centered")

st.title("🛍️ Amazon Review Sentiment Analyzer")
st.write("Enter a product review and get sentiment prediction.")

# Input box
user_input = st.text_area("Enter Review Text:")

if st.button("Analyze Sentiment"):

    if user_input.strip() == "":
        st.warning("Please enter a review.")
    else:
        # Preprocess text
        cleaned_text = preprocess(user_input)

        # Vectorize
        vectorized_text = vectorizer.transform([cleaned_text])

        # Predict
        prediction = model.predict(vectorized_text)[0]
        probability = model.predict_proba(vectorized_text)[0]

        # Output
        if prediction == 1:
            sentiment = "Negative 😡"
        else:
            sentiment = "Positive 😊"

        st.subheader(f"Prediction: {sentiment}")

        st.write("### Confidence Scores:")
        st.write(f"Negative: {probability[1]:.2f}")
        st.write(f"Positive: {probability[0]:.2f}")

        # Optional: show cleaned text
        with st.expander("See Preprocessed Text"):
            st.write(cleaned_text)
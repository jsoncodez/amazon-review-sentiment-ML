import streamlit as st
import joblib
from preprocess_text import preprocess


st.set_page_config(
    page_title="Product Review Sentiment Analysis",
    layout="centered"
)

st.title("Product Review Sentiment Analysis")
st.write("Enter a review to predict sentiment (Positive/Negative)")


# Model selection
model_option = st.selectbox(
    "Choose Model",
    ("Naive Bayes", "AdaBoost")
)


# Load model pipeline

@st.cache_resource(show_spinner=False)
def load_pipeline(model_option):
    if model_option == "Naive Bayes":
        return joblib.load("./model/naive_bayes_pipeline.pkl")
    else:
        return joblib.load("./model/adaboost_pipeline.pkl")

pipeline = load_pipeline(model_option)


# Text Box
user_input = st.text_area("Enter Review Text:", height=150)

# Predict Button
if st.button("Predict Sentiment"):
    if user_input.strip() == "":
        st.warning("Please enter a review text.")
    else:
        # Preprocess the input
        processed_text = preprocess(user_input)

        # Predict sentiment
        prediction = pipeline.predict([processed_text])[0]

        sentiment = "Negative" if prediction == 1 else "Positive"
        st.success(f"Predicted Sentiment: {sentiment}")


import streamlit as st
import joblib
import pandas as pd
import os
from preprocess_text import preprocess


MODEL_PATH = "./model/naive_bayes_pipeline.pkl"
FEEDBACK_PATH = "./data/feedback.csv"
RETRAIN_THRESHOLD = 20  # retrain after 20 new samples


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()



def save_feedback(text, label):
    os.makedirs("./data", exist_ok=True)

    new_data = pd.DataFrame({
        "review": [text],
        "label": [label]
    })

    if os.path.exists(FEEDBACK_PATH):
        new_data.to_csv(FEEDBACK_PATH, mode='a', header=False, index=False)
    else:
        new_data.to_csv(FEEDBACK_PATH, index=False)

    check_retrain()


st.title("Sentiment Analysis with Feedback Loop")

user_input = st.text_area("Enter Review")

if "prediction" not in st.session_state:
    st.session_state.prediction = None

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Enter text")
    else:
        processed = preprocess(user_input)
        pred = model.predict([processed])[0]
        st.session_state.prediction = pred

        sentiment = "Negative" if pred == 1 else "Positive"
        st.success(f"Prediction: {sentiment}")


if st.session_state.prediction is not None:
    st.subheader("Was this correct?")

    col1, col2 = st.columns(2)

    if col1.button("Correct"):
        label = st.session_state.prediction

        save_feedback(user_input, label)
        st.success("Feedback saved!")

    if col2.button("Incorrect"):
        corrected_label = 0 if st.session_state.prediction == 1 else 1

        save_feedback(user_input, corrected_label)
        st.success("Corrected feedback saved!")




# Auto Retrain
def check_retrain():
    df = pd.read_csv(FEEDBACK_PATH)

    if len(df) % RETRAIN_THRESHOLD == 0:
        retrain_model()
        st.success("Model retrained with new feedback!")


    #retrain
def retrain_model():
    import pandas as pd
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import make_pipeline
    from sklearn.utils import compute_sample_weight

    # Load base dataset
    try:
        base_df = pd.read_csv("./data/Amazon_Reviews.csv", nrows=20000)
    except Exception as e:
        st.error(f"Error loading base dataset: {e}")
        return

    # Keep only needed columns and drop rows with missing data
    required_cols = ['Review Text', 'Rating']
    for col in required_cols:
        if col not in base_df.columns:
            st.error(f"Missing column in dataset: {col}")
            return

    base_df = base_df.dropna(subset=required_cols)

    # Extract numeric rating
    base_df['Rating Value'] = base_df['Rating'].str.extract(r'(\d+)').astype(int)

    # Convert to binary sentiment: 1=negative, 0=positive
    base_df['label'] = base_df['Rating Value'].apply(lambda x: 1 if x <= 2 else 0)

    # Preprocess review text
    base_df['review'] = base_df['Review Text'].apply(preprocess)

    # Keep only 'review' and 'label'
    base_df = base_df[['review', 'label']]

    # Load feedback
    if os.path.exists(FEEDBACK_PATH):
        feedback_df = pd.read_csv(FEEDBACK_PATH)
        # Ensure feedback has the same columns
        if 'review' not in feedback_df.columns or 'label' not in feedback_df.columns:
            st.error("Feedback CSV missing required columns 'review' and 'label'. Skipping retrain.")
            return
        combined = pd.concat([base_df, feedback_df], ignore_index=True)
    else:
        combined = base_df

    X = combined['review']
    y = combined['label']

    # Vectorize text
    vectorizer = TfidfVectorizer(max_features=10000)
    X_vec = vectorizer.fit_transform(X)

    # Compute sample weights for class imbalance
    weights = compute_sample_weight(class_weight='balanced', y=y)

    # Train Naive Bayes
    model = MultinomialNB()
    model.fit(X_vec, y, sample_weight=weights)

    # Save pipeline
    pipeline = make_pipeline(vectorizer, model)
    os.makedirs("./model", exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    st.cache_resource.clear()
    st.success("Model retrained successfully!")

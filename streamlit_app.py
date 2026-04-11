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
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import make_pipeline
    from sklearn.utils import compute_sample_weight

    # Load original dataset
    base_df = pd.read_csv("./data/Amazon_Reviews.csv", nrows=20000)
    base_df = base_df.dropna(subset=['Review Text', 'Rating'])

    base_df['Rating Value'] = base_df['Rating'].str.extract(r'(\d+)').astype(int)
    base_df['label'] = base_df['Rating Value'].apply(lambda x: 1 if x <= 2 else 0)

    base_df['Review Text'] = base_df['Review Text'].apply(preprocess)

    base_df = base_df[['Review Text', 'label']]
    base_df.columns = ['review', 'label']

    # Load feedback
    feedback_df = pd.read_csv(FEEDBACK_PATH)

    # Combine
    combined = pd.concat([base_df, feedback_df], ignore_index=True)

    X = combined['review']
    y = combined['label']


    vectorizer = TfidfVectorizer(max_features=10000)

    X_vec = vectorizer.fit_transform(X)


    weights = compute_sample_weight(class_weight='balanced', y=y)


    model = MultinomialNB()
    model.fit(X_vec, y, sample_weight=weights)


    pipeline = make_pipeline(vectorizer, model)

    os.makedirs("./model", exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)


    st.cache_resource.clear()

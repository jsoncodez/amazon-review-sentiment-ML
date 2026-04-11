"""
# install requirements
# run: pip install -r requirements.txt

# -----------------------------------------------
# Project Title: Sentiment Analysis on Product Reviews ML - Naive Bayes
# Author: @jscodez
# Description:
# This project focuses on building a sentiment analysis model that classifies product
# reviews into positive and negative categories based on their rating (1-5).
#
#
# The model is based on Multinomial Naive Bayes and uses TF-IDF vectorization for feature extraction
# (REVIEW TEXT, REVIEW RATING)->
#       CLASSIFIED Sentiment (Ratings 3-5 are classified as Positive, and ratings 1-2 are classified as Negative.)
#
# Future Goals and Enhancements:
# 1. **Improve Model Performance**:
#    - Experiment with different models (Logistic Regression, Support Vector Machines).
#    - Tune hyperparameters to optimize accuracy and other metrics.
#
# 2. **Handle Imbalanced Data and Boosting**:
#    - Implement Boosting to weight important words that have a higher relationship to ratings.
#    - Implement data balancing techniques like SMOTE or undersampling to improve performance for underrepresented classes.
#
# 3. **Text Preprocessing Enhancements**:
#    - Integrate advanced preprocessing steps such as removing stopwords, stemming, and lemmatization.
#    - Handle contractions (e.g., "doesn't" to "does not") and special characters better.
#
# 4. **Additional Evaluation Metrics & Visualization**:
#    - Implement additional evaluation metrics precision-recall curves.
#    - Use cross-validation to improve model robustness.
#
# 5. **GUI?**:
#
# 6. **Deployment**:
#    - Deploy the model as a web service (using Flask/Django) to allow real-time sentiment analysis.
#    - Build a front-end interface where users can input reviews and get predictions.
#
# 7. **Real-Time Model Improvement**:
#    - Add feedback loops for users to submit corrections, which could be used to fine-tune and improve the model.
#
# 8. **Advanced NLP Techniques**:
#    - Explore using **word embeddings** (like Word2Vec, GloVe) to improve text feature extraction.
#    - Try deep learning models (e.g., LSTM, BERT) for improved sentiment analysis.
#
# 9. **Model Interpretability**:
#    - Alternative implementations

# 10. **Extend to Multi-Class Classification**:
#    - Adapt the model to handle more granular sentiment classification (e.g., "1" = very negative, "3" = neutral, "5" = very positive).
#    - Apply multi-class classifiers and compare results.
# -----------------------------------------------

"""

import os
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn import metrics
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
import joblib
from sklearn.pipeline import make_pipeline

import matplotlib.pyplot as plt
import kagglehub

from wordcloud_generator import generate_wordcloud
from preprocess_text import preprocess

#FROM KAGGLE WEBSITE DATASETS https://www.kaggle.com/datasets/bittlingmayer/amazonreviews/data
dataset_id = "dongrelaxman/amazon-reviews-dataset"
download_path = "./data"

#os.makedirs(download_path, exist_ok=True)   #validating if path exists


# DOWNLOAD KAGGLE AMAZON REVIEW DATASET
# path = kagglehub.dataset_download(
#     dataset_id,
#     output_dir=download_path,
# )

# print(f"Dataset downloaded to: {path}")
print("Using local dataset in ./data/Amazon_Reviews.csv")

# LOAD DATASET FROM KAGGLE
# Load 2000 reviews at random
df = pd.read_csv('data/Amazon_Reviews.csv', skiprows=lambda i: i>0 and i%20!=0)

# PRINT PREVIEW OF DATA
# print(df.head(20))
# print(df.sample(5)) #randomizes

# PRINT COLUMN NAMES
# print(df.columns.values)
# print(df.columns)
# print(list(df.columns))
#print(df[['Rating', 'Review Title', 'Review Text']].sample(10))

# print("\n\n\n...this is df info...\n")
# print(df.info())
# print(df[['Rating']].describe())
# print(df['Rating'].unique())


# PREPROCESSING DATA TO REMOVE ANY WITHOUT A RATING (NaN value)
df = df.dropna(subset=['Rating'])

    # RATINGS SHOW AS STRING, EXTRACT DATA FROM TEXT TO GET RATING, PREPROCESS DATA TO SHOW RATING AS INT
df['Rating Value'] = df['Rating'].str.extract(r'(\d+)').astype(int)


# print("===================printing df after preprocessing dataset===================\n")
# print(df)
# print(list(df.columns))
# print(df.sample(10))


rating_counts = df['Rating Value'].value_counts()
rating_counts = rating_counts.sort_index() #sort based on index increment 1-5 in order


# GRAPH RATING DISTRIBUTION - BAR GRAPH
rating_counts.plot(kind='bar')
plt.subplots_adjust(bottom=0.4)


plt.xlabel('Rating 1-5')
plt.ylabel('Count')


plt.show()


# CREATE TRAINING DATA FRAME - 20K reviews
training_df = pd.read_csv('data/Amazon_Reviews.csv', nrows=20000)
# df = pd.read_csv('data/Amazon_Reviews.csv', skiprows=lambda i: i>0 and i%20!=0)



training_df = training_df.dropna(subset=['Review Text'])    #Remove rows where there is no review text NaN
training_df = training_df.dropna(subset=['Rating'])         #Remove rows where there is no rating NaN
training_df = training_df[training_df['Review Text'] != 'Review text not found']    #Remove rows with review text not found



training_df['Rating Value'] = training_df['Rating'].str.extract(r'(\d+)').astype(int)
training_df['Binary Sentiment Label'] = training_df['Rating Value'].apply(lambda x: 1 if x <=2 else 0).astype(int)


print(training_df.sample(10)[['Review Text', 'Rating Value']])


# print ("JOINED REVIEWS BELOW BEFORE PROCESSING\n\n==========+++++++++++++++++++++++++")
# print (joined_reviews)

training_df['Review Text'] = training_df['Review Text'].apply(preprocess)   #apply preprocess function from preprocess.py

joined_reviews = " ".join(training_df['Review Text'])

# print ("\n\n\nAFTER PREPROCESSING+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++ \n")
# print(training_df[['Review Text', 'Binary Sentiment Label']].head(10))


# print("\n\n=========TRAINING_DF COLUMNS==========\n")
# print(list(training_df.columns))
# selected_columns = ['Review Text', 'Rating Value']
# first_10_rows = training_df[selected_columns].head(10)
# print(first_10_rows)


# WORDCLOUD CALL FUNCTION
all_stopwords = generate_wordcloud(joined_reviews)


# TRAINING SET AND TESTING SET CONFIG
# associating 'review text' w/ 'rating value'

""" MANUALLY SPLIT OF DATASET
#Train Dataset
# feature_xTrain = df[['Rating Value']]
# target_yTrain = df[['Review Text']]
#Test Dataset
# feature_xTrain = df[['Rating Value']]
# target_yTrain = df[['Review Text']]
"""

xReviewText = training_df['Review Text']
yRating = training_df['Binary Sentiment Label']

# INTITIALIZING DATA FEATURE VARIABLES TO AVOID POTENTIAL ERRORS
xTrain_feature = None
xTest_feature = None
yTrain_target = None
yTest_target = None


xTrain_feature, xTest_feature, yTrain_target, yTest_target = train_test_split(xReviewText, yRating, test_size=0.2)


# WORD FREQUENCY - VECTORIZE - BUILDS BAG OF WORDS
## applied stopwords in vectorizing for optimization and less debugging
vectorized = CountVectorizer(
    stop_words = all_stopwords,
    # max_df = .9,          #deciding to remove max freq attribute to have more granular control
    ngram_range = (1, 2)    #need to review tuples words and how to implement better ******

)


# TRANSFORM TO FEATURE VECTORS
df_train = vectorized.fit_transform(xTrain_feature)
df_test = vectorized.transform(xTest_feature)

# USING NAIVE BAYES MODEL -> it classifies based on model
model = MultinomialNB(alpha=1.0)    #alpha weight = 1
# model = MultinomialNB(class_prior='balanced')

model.fit(df_train, yTrain_target);

# MAKE PREDICTION USING TEST SET i.e. 20%
y_test_prediction = model.predict(df_test)

# EVALUATE - CLASSIFICATION REPORT AND CONFUSION MATRIX
print("\nClassification Report:")
print(classification_report(yTest_target, y_test_prediction))

print("\nConfusion Matrix:")
print(confusion_matrix(yTest_target, y_test_prediction))

#PRINT ACCURACY
print("Naive Bayes Accuracy: %.2f%%" % (metrics.accuracy_score(yTest_target, y_test_prediction)*100))



print("============================================\n ADABOOST START \n============================================")


X_train = None
y_train = None

x_test = None
y_test = None


tfid_vectorizer = TfidfVectorizer(max_features=10000, stop_words= all_stopwords)


x = tfid_vectorizer.fit_transform(training_df['Review Text'])

y = training_df['Binary Sentiment Label']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

# WEAK LEARNER CLASSIFIER - Decision tree method
weak_learner = DecisionTreeClassifier(max_depth = 1)
# weak_learner = DecisionTreeClassifier(max_depth = 1, criterion='entropy')

trained_adaboost = AdaBoostClassifier(
                                        weak_learner,
                                        n_estimators=150    #how many weak learners should i train 1 after another
                    )

adaboost_pipeline = make_pipeline(tfid_vectorizer, trained_adaboost)

trained_adaboost.fit(x_train, y_train)  #train model


# PRINTING OUT PIPELINE FOR TOP ASSOCIATIONS AND STRONG RELATIONSHIPS
feature_names = tfid_vectorizer.get_feature_names_out()
importances = trained_adaboost.feature_importances_

sorted_idx = np.argsort(importances)[::-1]

top_n=10
top_words = [(feature_names[i], importances[i]) for i in sorted_idx[:top_n]]

# PRINT TOP 10 WORDS WITH STRONGEST RELATIONSHIP TO SENTIMENT
print(f"Top {top_n} words most strongly related to sentiment:")
for word, importance in top_words:
    print(f"{word}: {importance*100:.4f}%")

# PREDICT
y_pred = trained_adaboost.predict(x_test)

# EVALUATE - CLASSIFICATION REPORT AND CONFUSION MATRIX
    # Print detailed classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


    # Print confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# PRINT ACCURACY
accuracy = accuracy_score(y_test, y_pred)*100

print(f"AdaBoost Model Accuracy: {accuracy:.4f}%")



# Naive pipeline
nb_pipeline = make_pipeline(vectorized, model)
joblib.dump(nb_pipeline, "./model/naive_bayes_pipeline.pkl")
print("Naive Bayes pipeline saved!")

# AdaBoost pipeline
adaboost_pipeline = make_pipeline(tfid_vectorizer, trained_adaboost)
joblib.dump(adaboost_pipeline, "./model/adaboost_pipeline.pkl")
print("AdaBoost pipeline saved!")





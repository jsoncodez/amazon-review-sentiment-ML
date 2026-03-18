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


import re
import numpy as np
import pandas as pd
from wordcloud import WordCloud, STOPWORDS, ImageColorGenerator
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn import metrics
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import kagglehub
import contractions


#FROM KAGGLE WEBSITE DATASETS https://www.kaggle.com/datasets/bittlingmayer/amazonreviews/data
dataset_id = "dongrelaxman/amazon-reviews-dataset"
download_path = "./data"

# DOWNLOAD KAGGLE AMAZON REVIEW DATASET
path = kagglehub.dataset_download(
    dataset_id,
    output_dir=download_path,
)

# path = kagglehub.dataset_download(
#     'dongrelaxman/amazon-reviews-dataset',
#     output_dir='./data'
# )

print(f"Dataset downloaded to: {path}")


# LOAD DATASET FROM KAGGLE
# Load 2000 reviews at random
df = pd.read_csv('data/Amazon_Reviews.csv', skiprows=lambda i: i>0 and i%20!=0)


# Preview the data
# print(df.head(20))
print(df.sample(5)) #randomizes

# Print column names
print(df.columns.values)
print(df.columns)
print(list(df.columns))


print(df[['Rating', 'Review Title', 'Review Text']].sample(10))


print("\n\n\n...this is df info...\n")
print(df.info())

print(df[['Rating']].describe())
# print(df['Rating'].unique())


# PREPROCESSING DATA TO REMOVE ANY WITHOUT A RATING (NaN value)
df = df.dropna(subset=['Rating'])
# RATINGS SHOW AS STRING, PREPROCESS DATA TO SHOW RATING AS INT


df['Rating Value'] = df['Rating'].str.extract(r'(\d+)').astype(int)
# df['Rating Value'] = df['Rating'].str.extract(r'(\d+)').astype(int)
print("===================printing df after preprocessing dataset===================\n")
print(df)
print(list(df.columns))
print(df.sample(10))


rating_counts = df['Rating Value'].value_counts()
rating_counts = rating_counts.sort_index() #sort based on index increment 1-5 in order
print("\t\t\t\trating count category:\n")
print(rating_counts)


# GRAPH RATING DISTRIBUTION - BAR GRAPH
rating_counts.plot(kind='bar')


plt.subplots_adjust(bottom=0.4)

plt.xlabel('Rating Value')
plt.ylabel('Count')
plt.xlabel('Distribution of Ratings')

plt.show()

# WORD CLOUD

training_df = pd.read_csv('data/Amazon_Reviews.csv', nrows=20000)
# df = pd.read_csv('data/Amazon_Reviews.csv', skiprows=lambda i: i>0 and i%20!=0)

# training_df = training_df.dropna(subset=['Review Text', 'Rating'])
training_df = df.dropna(subset=['Review Text'])

training_df = df.dropna(subset=['Rating'])

training_df = training_df[training_df['Review Text'] != 'Review text not found']


training_df['Rating Value'] = training_df['Rating'].str.extract(r'(\d+)').astype(int)
training_df['Binary Sentiment Label'] = training_df['Rating Value'].apply(lambda x: 1 if x <=2 else 0).astype(int)

print ("BEFORE PREPROCESSING+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++ \n\n")
print(training_df.head(10)[['Review Text', 'Rating Value']])



def preprocess(text):

    """
    #MANUAL TEXT PROCESSING

    sep_words = text.split()

    mod_text = ' '.join(sep_words)

    # REMOVING LEADING/TRAILLING WHITESPACE
    mod_text = mod_text.strip()
    """
    contractions = {
        "i'm": "i am",
        "you're": "you are",
        "he's": "he is",
        "she's": "she is",
        "it's": "it is",
        "we're": "we are",
        "they're": "they are",
        "i've": "i have",
        "you've": "you have",
        "we've": "we have",
        "they've": "they have",
        "i'd": "i would",
        "you'll": "you will",
        "we'll": "we will",
        "they'll": "they will",
        "i'll": "i will",

        "can't": "cannot",
        "don't": "do not",
        "didn't": "did not",
        "isn't": "is not",
        "aren't": "are not",
        "wasn't": "was not",
        "weren't": "were not",
        "won't": "will not",
        "hasn't": "has not",
        "haven't": "have not",
        "hadn't": "had not",
        "shouldn't": "should not",
        "wouldn't": "would not",
        "couldn't": "could not",
        "mightn't": "might not",
        "mustn't": "must not",
        "needn't": "need not",
        "oughtn't": "ought not",
        "would've": "would have",
        "could've": "could have",
        "should've": "should have",

        "what's": "what is",
        "who's": "who is",
        "where's": "where is",
        "when's": "when is",
        "why's": "why is",
        "how's": "how is",
        "that's": "that is",
        "this's": "this is",

        "let's": "let us",
        "here's": "here is",
        "there's": "there is",
        "who've": "who have",
        "i'll": "i will",
        "we'll": "we will",
        "you'll": "you will"
    }


    text = str(text).lower()
    # text = text.lower()

    #ITERATE THROUGH TO EXPAND CONTRACTIONS i.e. don't => do not
    ## need to add ability to detect misspelled words that still would be considered contraction
    for contraction, expansion in contractions.items():
        text = re.sub(r'\b' + contraction + r'\b', expansion, text)

    #IMPORTED re for regex - syntax: re.sub(pattern, replace, string, count = 0, flags=0)

    text = re.sub(r'[^\w\s]', '', text)                        # punctuation, white spaces



    text = re.sub(r'\d+', '', text)  # multiple numbers
    text = re.sub(r'\d{1,4}[-/.]\d{1,2}[-/.]\d{2,4}', '', text)  # remove dates
    text = re.sub(r'<.*?>', '', text)
    #
    # emoji_pattern = re.compile("[\U0001F600-\U0001F64F\u2600-\u26FF\u2700-\u27BF\u2B50\u231A\uFE0F]+", flags=re.UNICODE)#remove html tags
    #
    # text = re.sub(emoji_pattern, '', text)                                 # remove emojis
    text = re.sub(r'\s+', ' ', text).strip()                        # multiple spaces between words
    text = re.sub(r'^\s+|\s+$', '', text)                           #lead/trail whitespace
    text = re.sub(r'^\s+', '', text)
    text = text.strip()#lead/trail whitespace

    return text



# print ("JOINED REVIEWS BELOW BEFORE PROCESSING\n\n==========+++++++++++++++++++++++++")
# print (joined_reviews)

training_df['Review Text'] = training_df['Review Text'].apply(preprocess)

joined_reviews = " ".join(training_df['Review Text'])

# preprocess(joined_reviews)


print ("\n\n\nAFTER PREPROCESSING+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++ \n")
print(training_df.head(10)[['Review Text', 'Rating Value']])



"""
        #### IMPORTANT WORDS TO NOTE AND BOOST #####
        # bad cancelled third party would not waste money back
"""


all_stopwords = set(STOPWORDS)
all_stopwords.update('english')
custom_stopwords = ['why','doesn', 'hasn', 'haven', 'let', 'll', 'mustn', 're', 'shan', 've', 'weren', 'why', 'amazon',
                    'prime', 'seller', 'account', 'phone', 'day', 'product', 'i', 'today', 'package', 'item', 'delivery']

keep_words = {'not', 'no', 'nor', 'but', 'however', 'very', 'more', 'most', 'wasn', "wasn't", 'shouldn',
              "shouldn't", 'won', "won't", 'wouldn', "wouldn't", 'isn', "isn't", 'can', "can't", 'doesn',
              'don', "don't", 'hadn', "hadn't", 'couldn', "couldn't", "again", "against", "aren't", "because",
              "cannot", "does", "didn't", "doing","down", "off", "i'd", "yourself","why", "would", "should",
              "ever", "i'd", "like",}

all_stopwords.update(custom_stopwords)
all_stopwords = all_stopwords - keep_words
all_stopwords = list(all_stopwords)
all_stopwords.sort()



print("PRINTING ALL STOP WORDS BELOW ===================\n")
print(all_stopwords)

print("\n\n===================\n\n")

print(list(training_df.columns))
print(training_df['Review Text'].head(10))

# WORDCLOUD
wordcloud = WordCloud(width = 1600,
                      height = 800,
                      stopwords = all_stopwords,
                      background_color = 'gray',
                      max_words = 1000).generate(joined_reviews)

plt.figure(figsize=(15, 10))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')  # Don't show the axes for the word cloud
plt.show()

#REVIEW AND IMPROVE STOP WORDS TO REDUCE NOISE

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


xTrain_feature, xTest_feature, yTrain_target, yTest_target = train_test_split(xReviewText,yRating, test_size=0.2)


# WORD FREQUENCY - VECTORIZING - BUILDS BAG OF WORDS
## applied stopwords in vectorizing for optimization and less debugging
bagofwords = CountVectorizer(
    stop_words = all_stopwords,
    # max_df = .9,          #deciding to remove max freq attribute to have more granular control
    ngram_range = (1, 2)    #need to review tuples words and how to implement better ******

)
""""""
df_train = bagofwords.fit_transform(xTrain_feature)
df_test = bagofwords.transform(xTest_feature)

# print("Training Samples: %d, features: %d" % xTrain_feature.shape)
# print("Testing Samples: %d, features: %d" % xTest_feature.shape)

# print("Training Samples: %d, features: %d" % df_train.shape)
# print("Testing Samples: %d, features: %d" % df_test.shape)


# USING NAIVE BAYES MODEL -> it classifies based on model
model = MultinomialNB(alpha=1.0)
# model = MultinomialNB(class_prior='balanced')

model.fit(df_train, yTrain_target);

# MAKE PREDICTION USING TEST SET i.e. 20%
y_test_prediction = model.predict(df_test)


# EVALUATE
print(classification_report(yTest_target, y_test_prediction))

print("Accuracy: %.2f%%" % (metrics.accuracy_score(yTest_target, y_test_prediction)*100))


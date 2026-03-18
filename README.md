# Sentiment Analysis on Product Reviews

## Overview

This project is focused on **sentiment analysis** of product reviews. It classifies reviews based on their rating, using **Multinomial Naive Bayes** and **TF-IDF vectorization**. Ratings between 3-5 are considered **positive**, and ratings between 1-2 are considered **negative**. The model is designed to categorize reviews as either **positive** or **negative** based on the text content of the review.

### Project Highlights:
- **Classification Model**: Multinomial Naive Bayes
- **Text Preprocessing**: TF-IDF vectorizer
- **Target**: Predict sentiment (Positive/Negative) based on user ratings (1-5)

### Future Goals:
- **Improve Model Performance & Accuracy**
- **Advanced Preprocessing**: Utilize Boosting to weigh words with stronger relationship to sentiment. Implement additional text preprocessing steps like stemming and lemmatization.
- **Multi-Class Classification**: Extend the model to handle ratings beyond 1-5 (e.g., adding a "neutral" class).
- **Modularize code**: For easier maintenance and readability.
- **Deployment**: Deploy the model as a web service for real-time sentiment analysis.
- **Scale**
  
---

## Features

- **Simple to use and reverse eng**: Easy 2 step start up, boiler plate to train the sentiment analysis model using provided dataset of reviews.  With later capability for other services.
- **Model Evaluation**: Includes performance evaluation using **precision**, **recall**, and **F1-score**.

---

## Getting Started

### Prerequisites

You will need Python 3.x

You can install the required packages using **pip**:

```bash
pip install -r requirements.txt


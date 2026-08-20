# ============================================================
# DECODELABS - DATA SCIENCE PROJECT 4
# NLP & SENTIMENT ANALYSIS
# BATCH 2026
#
# SELF-CONTAINED PYTHON IDLE VERSION
# NO EXTERNAL DATASET REQUIRED
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import re
import joblib

from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

warnings.filterwarnings("ignore")

np.random.seed(42)

sns.set_style("whitegrid")


# ============================================================
# 1. DOWNLOAD REQUIRED NLTK RESOURCES
# ============================================================

print("=" * 80)
print("DECODELABS - DATA SCIENCE PROJECT 4")
print("NLP & SENTIMENT ANALYSIS")
print("=" * 80)

print("\nPreparing NLP resources...")

import nltk

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")

try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab")

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")

try:
    nltk.data.find("corpora/wordnet")
except LookupError:
    nltk.download("wordnet")

try:
    nltk.data.find("corpora/omw-1.4")
except LookupError:
    nltk.download("omw-1.4")

print("NLP resources ready.")


# ============================================================
# 2. CREATE SYNTHETIC PRODUCT REVIEW DATASET
# ============================================================

print("\n" + "=" * 80)
print("CREATING PRODUCT REVIEW DATASET")
print("=" * 80)

positive_reviews = [

    "This product is excellent and I absolutely love it",

    "Amazing quality and very fast delivery",

    "I am extremely happy with this purchase",

    "The product works perfectly and looks beautiful",

    "Fantastic product with excellent performance",

    "Great quality and worth every penny",

    "I highly recommend this product to everyone",

    "The delivery was fast and the packaging was excellent",

    "Very good product and amazing customer service",

    "This is one of the best products I have purchased",

    "Excellent value for money",

    "I am very satisfied with the quality",

    "The product exceeded my expectations",

    "Wonderful experience and fantastic product",

    "Very happy with my purchase",

    "The quality is outstanding",

    "Absolutely fantastic and easy to use",

    "The product is reliable and works very well",

    "Great purchase and excellent service",

    "I would definitely buy this product again",

    "The design is beautiful and the quality is excellent",

    "Very impressed with this product",

    "Fast shipping and great product",

    "Everything arrived perfectly and works great",

    "This product is much better than expected",

    "Excellent customer experience",

    "The product is simple and very effective",

    "I love the quality and performance",

    "Fantastic value and great quality",

    "Very pleased with this purchase",

    "The product feels premium and durable",

    "Great experience from start to finish",

    "I am completely satisfied",

    "Excellent product and quick delivery",

    "This product is reliable and useful",

    "Amazing performance and great design",

    "The product is perfect for my needs",

    "Very good quality for the price",

    "I would happily recommend this product",

    "The service was excellent and professional",

    "The product arrived on time and works perfectly",

    "I am delighted with this purchase",

    "Really good product with excellent quality",

    "The experience was smooth and enjoyable",

    "This was a fantastic purchase",

    "Very satisfied with the overall experience",

    "Excellent product with great features",

    "I love everything about this product",

    "The product performs amazingly well",

    "Highly recommended and worth buying"

]


negative_reviews = [

    "This product is terrible and I hate it",

    "Very poor quality and slow delivery",

    "I am extremely disappointed with this purchase",

    "The product does not work properly",

    "Terrible product with awful performance",

    "Poor quality and not worth the money",

    "I would not recommend this product",

    "The delivery was very late and the packaging was damaged",

    "Bad product and terrible customer service",

    "This is one of the worst products I have purchased",

    "Very poor value for money",

    "I am not satisfied with the quality",

    "The product failed to meet my expectations",

    "Awful experience and terrible product",

    "Very unhappy with my purchase",

    "The quality is extremely poor",

    "Absolutely terrible and difficult to use",

    "The product is unreliable and performs badly",

    "Bad purchase and poor service",

    "I would never buy this product again",

    "The design is poor and the quality is terrible",

    "Very disappointed with this product",

    "Slow shipping and bad product",

    "The package arrived damaged and the product was broken",

    "This product is much worse than expected",

    "Terrible customer experience",

    "The product is confusing and ineffective",

    "I dislike the quality and performance",

    "Poor value and terrible quality",

    "Very disappointed with this purchase",

    "The product feels cheap and poorly made",

    "Bad experience from start to finish",

    "I am completely dissatisfied",

    "Poor product and very slow delivery",

    "This product is unreliable and useless",

    "Terrible performance and bad design",

    "The product does not meet my needs",

    "Very bad quality for the price",

    "I would not recommend this product to anyone",

    "The service was terrible and unprofessional",

    "The product arrived late and did not work",

    "I regret this purchase",

    "Really bad product with poor quality",

    "The experience was frustrating and disappointing",

    "This was a terrible purchase",

    "Very dissatisfied with the overall experience",

    "Poor product with useless features",

    "I dislike almost everything about this product",

    "The product performs very badly",

    "Not recommended and definitely not worth buying"

]


# ============================================================
# 3. CREATE DATAFRAME
# ============================================================

positive_df = pd.DataFrame({
    "Review": positive_reviews,
    "Sentiment": "Positive"
})

negative_df = pd.DataFrame({
    "Review": negative_reviews,
    "Sentiment": "Negative"
})

df = pd.concat(
    [positive_df, negative_df],
    ignore_index=True
)

# Shuffle dataset

df = df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)


print(
    "\nDataset created successfully."
)

print(
    "Total reviews:",
    len(df)
)

print(
    "\nFirst five reviews:"
)

print(
    df.head()
)


# ============================================================
# 4. DATASET INFORMATION
# ============================================================

print("\n" + "=" * 80)
print("DATASET INFORMATION")
print("=" * 80)

print(
    "\nDataset shape:",
    df.shape
)

print(
    "\nSentiment distribution:"
)

print(
    df["Sentiment"].value_counts()
)

print(
    "\nMissing values:"
)

print(
    df.isnull().sum()
)


# ============================================================
# 5. SENTIMENT DISTRIBUTION VISUALIZATION
# ============================================================

plt.figure(
    figsize=(8, 5)
)

sns.countplot(
    data=df,
    x="Sentiment",
    hue="Sentiment",
    palette=["#2ecc71", "#e74c3c"],
    legend=False
)

plt.title(
    "Sentiment Distribution"
)

plt.xlabel(
    "Sentiment"
)

plt.ylabel(
    "Number of Reviews"
)

plt.tight_layout()

plt.show()


# ============================================================
# 6. TEXT PRE-PROCESSING
# ============================================================

print("\n" + "=" * 80)
print("TEXT PRE-PROCESSING")
print("=" * 80)

stop_words = set(
    stopwords.words("english")
)

lemmatizer = WordNetLemmatizer()


def preprocess_text(text):

    # Convert text to lowercase

    text = text.lower()

    # Remove punctuation and numbers

    text = re.sub(
        r"[^a-zA-Z\s]",
        "",
        text
    )

    # Tokenization

    tokens = word_tokenize(
        text
    )

    # Stop-word removal

    tokens = [
        word
        for word in tokens
        if word not in stop_words
    ]

    # Lemmatization

    tokens = [
        lemmatizer.lemmatize(
            word
        )
        for word in tokens
    ]

    # Join tokens

    return " ".join(tokens)


df["Processed_Review"] = (
    df["Review"]
    .apply(preprocess_text)
)


print(
    "\nOriginal vs processed text:"
)

print(
    df[
        [
            "Review",
            "Processed_Review"
        ]
    ].head(10)
)


# ============================================================
# 7. TEXT LENGTH FEATURE
# ============================================================

df["Review_Length"] = (
    df["Review"]
    .apply(len)
)


print(
    "\nAverage review length:",
    round(
        df["Review_Length"].mean(),
        2
    )
)


# ============================================================
# 8. TRAIN TEST SPLIT
# ============================================================

print("\n" + "=" * 80)
print("TRAIN / TEST SPLIT")
print("=" * 80)

X = df["Processed_Review"]

y = df["Sentiment"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print(
    "\nTraining reviews:",
    len(X_train)
)

print(
    "Testing reviews:",
    len(X_test)
)


# ============================================================
# 9. TF-IDF VECTORIZATION
# ============================================================

print("\n" + "=" * 80)
print("TF-IDF VECTORIZATION")
print("=" * 80)

tfidf = TfidfVectorizer(
    max_features=3000,
    ngram_range=(1, 2),
    min_df=1,
    max_df=0.95
)


X_train_tfidf = tfidf.fit_transform(
    X_train
)

X_test_tfidf = tfidf.transform(
    X_test
)


print(
    "\nTF-IDF vectorization completed."
)

print(
    "Training matrix shape:",
    X_train_tfidf.shape
)

print(
    "Testing matrix shape:",
    X_test_tfidf.shape
)


# ============================================================
# 10. DISPLAY IMPORTANT TF-IDF WORDS
# ============================================================

feature_names = (
    tfidf.get_feature_names_out()
)


print("\nNumber of TF-IDF features:")

print(
    len(feature_names)
)


print(
    "\nFirst 30 TF-IDF features:"
)

print(
    feature_names[:30]
)


# ============================================================
# 11. TRAIN NAIVE BAYES MODEL
# ============================================================

print("\n" + "=" * 80)
print("NAIVE BAYES CLASSIFIER")
print("=" * 80)

nb_model = MultinomialNB()

nb_model.fit(
    X_train_tfidf,
    y_train
)


nb_predictions = nb_model.predict(
    X_test_tfidf
)


# ============================================================
# 12. NAIVE BAYES EVALUATION
# ============================================================

nb_accuracy = accuracy_score(
    y_test,
    nb_predictions
)

nb_precision = precision_score(
    y_test,
    nb_predictions,
    pos_label="Positive"
)

nb_recall = recall_score(
    y_test,
    nb_predictions,
    pos_label="Positive"
)

nb_f1 = f1_score(
    y_test,
    nb_predictions,
    pos_label="Positive"
)


print(
    "\nNaive Bayes Results:"
)

print(
    "Accuracy:",
    round(nb_accuracy, 4)
)

print(
    "Precision:",
    round(nb_precision, 4)
)

print(
    "Recall:",
    round(nb_recall, 4)
)

print(
    "F1 Score:",
    round(nb_f1, 4)
)


print(
    "\nClassification Report:"
)

print(
    classification_report(
        y_test,
        nb_predictions
    )
)


# ============================================================
# 13. TRAIN SVM MODEL
# ============================================================

print("\n" + "=" * 80)
print("SUPPORT VECTOR MACHINE CLASSIFIER")
print("=" * 80)

svm_model = LinearSVC(
    C=1.0,
    random_state=42
)

svm_model.fit(
    X_train_tfidf,
    y_train
)


svm_predictions = svm_model.predict(
    X_test_tfidf
)


# ============================================================
# 14. SVM EVALUATION
# ============================================================

svm_accuracy = accuracy_score(
    y_test,
    svm_predictions
)

svm_precision = precision_score(
    y_test,
    svm_predictions,
    pos_label="Positive"
)

svm_recall = recall_score(
    y_test,
    svm_predictions,
    pos_label="Positive"
)

svm_f1 = f1_score(
    y_test,
    svm_predictions,
    pos_label="Positive"
)


print(
    "\nSVM Results:"
)

print(
    "Accuracy:",
    round(svm_accuracy, 4)
)

print(
    "Precision:",
    round(svm_precision, 4)
)

print(
    "Recall:",
    round(svm_recall, 4)
)

print(
    "F1 Score:",
    round(svm_f1, 4)
)


print(
    "\nClassification Report:"
)

print(
    classification_report(
        y_test,
        svm_predictions
    )
)


# ============================================================
# 15. MODEL COMPARISON
# ============================================================

print("\n" + "=" * 80)
print("MODEL COMPARISON")
print("=" * 80)

comparison = pd.DataFrame({

    "Model": [
        "Naive Bayes",
        "SVM"
    ],

    "Accuracy": [
        nb_accuracy,
        svm_accuracy
    ],

    "Precision": [
        nb_precision,
        svm_precision
    ],

    "Recall": [
        nb_recall,
        svm_recall
    ],

    "F1_Score": [
        nb_f1,
        svm_f1
    ]
})


print(
    "\n",
    comparison.round(4)
)


# ============================================================
# 16. MODEL COMPARISON VISUALIZATION
# ============================================================

comparison_plot = comparison.melt(
    id_vars="Model",
    var_name="Metric",
    value_name="Score"
)


plt.figure(
    figsize=(10, 6)
)

sns.barplot(
    data=comparison_plot,
    x="Metric",
    y="Score",
    hue="Model"
)

plt.title(
    "Naive Bayes vs SVM Performance"
)

plt.ylim(
    0,
    1.05
)

plt.tight_layout()

plt.show()


# ============================================================
# 17. CONFUSION MATRIX - NAIVE BAYES
# ============================================================

nb_cm = confusion_matrix(
    y_test,
    nb_predictions,
    labels=[
        "Negative",
        "Positive"
    ]
)


plt.figure(
    figsize=(7, 5)
)

sns.heatmap(
    nb_cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=[
        "Negative",
        "Positive"
    ],
    yticklabels=[
        "Negative",
        "Positive"
    ]
)

plt.title(
    "Naive Bayes Confusion Matrix"
)

plt.xlabel(
    "Predicted"
)

plt.ylabel(
    "Actual"
)

plt.tight_layout()

plt.show()


# ============================================================
# 18. CONFUSION MATRIX - SVM
# ============================================================

svm_cm = confusion_matrix(
    y_test,
    svm_predictions,
    labels=[
        "Negative",
        "Positive"
    ]
)


plt.figure(
    figsize=(7, 5)
)

sns.heatmap(
    svm_cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=[
        "Negative",
        "Positive"
    ],
    yticklabels=[
        "Negative",
        "Positive"
    ]
)

plt.title(
    "SVM Confusion Matrix"
)

plt.xlabel(
    "Predicted"
)

plt.ylabel(
    "Actual"
)

plt.tight_layout()

plt.show()


# ============================================================
# 19. SELECT BEST MODEL
# ============================================================

if svm_f1 >= nb_f1:

    best_model = svm_model

    best_model_name = "SVM"

    best_f1 = svm_f1

else:

    best_model = nb_model

    best_model_name = "Naive Bayes"

    best_f1 = nb_f1


print("\n" + "=" * 80)
print("BEST MODEL")
print("=" * 80)

print(
    "Best model:",
    best_model_name
)

print(
    "Best F1 Score:",
    round(
        best_f1,
        4
    )
)


# ============================================================
# 20. PREDICT NEW REVIEWS
# ============================================================

print("\n" + "=" * 80)
print("TESTING NEW REVIEWS")
print("=" * 80)


new_reviews = [

    "I absolutely love this product and the quality is amazing",

    "This product is terrible and completely useless",

    "The delivery was fast and the product works perfectly",

    "I am disappointed with this purchase and would not recommend it",

    "Excellent product with fantastic performance",

    "Very poor quality and terrible customer service",

    "This is a wonderful product and I am very happy",

    "The product broke immediately and was a waste of money"

]


processed_new_reviews = [
    preprocess_text(review)
    for review in new_reviews
]


new_reviews_tfidf = tfidf.transform(
    processed_new_reviews
)


new_predictions = (
    best_model.predict(
        new_reviews_tfidf
    )
)


print(
    "\nPredictions:"
)


for review, prediction in zip(
    new_reviews,
    new_predictions
):

    print(
        "\nReview:",
        review
    )

    print(
        "Predicted Sentiment:",
        prediction
    )


# ============================================================
# 21. CREATE PREDICTION DATAFRAME
# ============================================================

prediction_df = pd.DataFrame({

    "Review":
        new_reviews,

    "Predicted_Sentiment":
        new_predictions
})


print(
    "\nPrediction table:"
)

print(
    prediction_df
)


# ============================================================
# 22. SAVE DATASET
# ============================================================

df.to_csv(
    "sentiment_reviews_dataset.csv",
    index=False
)

print(
    "\nSaved: sentiment_reviews_dataset.csv"
)


# ============================================================
# 23. SAVE MODEL COMPARISON
# ============================================================

comparison.to_csv(
    "sentiment_model_comparison.csv",
    index=False
)

print(
    "Saved: sentiment_model_comparison.csv"
)


# ============================================================
# 24. SAVE NEW PREDICTIONS
# ============================================================

prediction_df.to_csv(
    "new_review_predictions.csv",
    index=False
)

print(
    "Saved: new_review_predictions.csv"
)


# ============================================================
# 25. SAVE TF-IDF FEATURES
# ============================================================

tfidf_features_df = pd.DataFrame({

    "Feature":
        feature_names

})

tfidf_features_df.to_csv(
    "tfidf_features.csv",
    index=False
)

print(
    "Saved: tfidf_features.csv"
)


# ============================================================
# 26. SAVE MODELS
# ============================================================

joblib.dump(
    best_model,
    "best_sentiment_model.pkl"
)

print(
    "Saved: best_sentiment_model.pkl"
)


joblib.dump(
    tfidf,
    "tfidf_vectorizer.pkl"
)

print(
    "Saved: tfidf_vectorizer.pkl"
)


# ============================================================
# 27. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("PROJECT 4 COMPLETED SUCCESSFULLY")
print("=" * 80)

print(
    "\nTotal reviews:",
    len(df)
)

print(
    "Training reviews:",
    len(X_train)
)

print(
    "Testing reviews:",
    len(X_test)
)

print(
    "TF-IDF features:",
    len(feature_names)
)

print(
    "\nNaive Bayes:"
)

print(
    "Precision:",
    round(nb_precision, 4)
)

print(
    "Recall:",
    round(nb_recall, 4)
)

print(
    "F1 Score:",
    round(nb_f1, 4)
)

print(
    "\nSVM:"
)

print(
    "Precision:",
    round(svm_precision, 4)
)

print(
    "Recall:",
    round(svm_recall, 4)
)

print(
    "F1 Score:",
    round(svm_f1, 4)
)

print(
    "\nBest model:",
    best_model_name
)

print(
    "Best F1 Score:",
    round(best_f1, 4)
)


print("\nTechniques completed:")

print("1. Text preprocessing")

print("2. Tokenization")

print("3. Stop-word removal")

print("4. Lemmatization")

print("5. TF-IDF vectorization")

print("6. Train/test split")

print("7. Naive Bayes classification")

print("8. Support Vector Machine classification")

print("9. Precision evaluation")

print("10. Recall evaluation")

print("11. F1-score evaluation")

print("12. Confusion matrix")

print("13. New review prediction")


print("\nOutput files created:")

print(
    "- sentiment_reviews_dataset.csv"
)

print(
    "- sentiment_model_comparison.csv"
)

print(
    "- new_review_predictions.csv"
)

print(
    "- tfidf_features.csv"
)

print(
    "- best_sentiment_model.pkl"
)

print(
    "- tfidf_vectorizer.pkl"
)


print("\n" + "=" * 80)
print("DECODELABS PROJECT 4 - COMPLETE")
print("=" * 80)

input(
    "\nPress ENTER to close..."
)

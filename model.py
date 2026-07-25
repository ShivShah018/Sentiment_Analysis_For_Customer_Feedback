"""
Model Training and Evaluation Pipeline for Sentiment Analysis.

This module loads the preprocessed customer feedback dataset, executes text cleaning
and TF-IDF feature extraction, trains a balanced Logistic Regression classifier,
evaluates model performance on a stratified test set, and serializes artifacts.
"""

import os
import re
import joblib
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# Download required NLTK resources
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('punkt_tab', quiet=True)


def preprocess_text(text: str) -> str:
    """
    Clean and normalize input feedback text.

    Args:
        text (str): Raw feedback text string.

    Returns:
        str: Lowercased, noise-stripped, tokenized, and stopword-filtered string.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    tokens = [t for t in tokens if t not in stop_words]
    return ' '.join(tokens)


def train_and_evaluate():
    """Execute the end-to-end model training, evaluation, and saving pipeline."""
    dataset_path = 'data/sentiment_dataset.csv'
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Dataset not found at '{dataset_path}'. Please run download_data.py first."
        )

    print("Loading customer feedback dataset...")
    df = pd.read_csv(dataset_path)
    print(f"Loaded {len(df)} samples.")
    print("Sentiment distribution:\n", df['sentiment'].value_counts())

    print("\nPreprocessing text feedback...")
    df['cleaned_text'] = df['text'].apply(preprocess_text)

    # Prune any empty rows after cleaning
    df = df[df['cleaned_text'].str.strip().astype(bool)].reset_index(drop=True)
    print(f"Dataset size post-cleaning: {len(df)} samples.")

    # Stratified 85/15 train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        df['cleaned_text'],
        df['sentiment'],
        test_size=0.15,
        random_state=42,
        stratify=df['sentiment']
    )
    print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}")

    # Construct sublinear TF-IDF + balanced Logistic Regression pipeline
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=10000, ngram_range=(1, 3), sublinear_tf=True)),
        ('classifier', LogisticRegression(max_iter=2000, random_state=42, class_weight='balanced'))
    ])

    print("\nTraining Logistic Regression model...")
    pipeline.fit(X_train, y_train)

    # Evaluate model performance
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred))

    # Save artifacts
    os.makedirs('models', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    joblib.dump(pipeline, 'models/sentiment_model.pkl')
    joblib.dump(df, 'data/processed_data.pkl')
    print("Model pipeline and processed dataset saved successfully!")
    return pipeline


def predict_sentiment(pipeline, text: str) -> dict:
    """
    Predict sentiment class and confidence probabilities for input text.

    Args:
        pipeline: Trained scikit-learn Pipeline object.
        text (str): Input text string.

    Returns:
        dict: Sentiment label, confidence score, and probability dictionary.
    """
    cleaned = preprocess_text(text)
    prediction = pipeline.predict([cleaned])[0]
    probabilities = pipeline.predict_proba([cleaned])[0]
    return {
        'sentiment': prediction,
        'confidence': float(max(probabilities)),
        'probabilities': dict(zip(pipeline.classes_, probabilities.tolist()))
    }


if __name__ == "__main__":
    trained_pipeline = train_and_evaluate()

    # Demonstration predictions
    sample_feedbacks = [
        "This product exceeded all my expectations, absolutely incredible quality!",
        "Complete waste of money, poor customer support and broken parts.",
        "It is an okay product, met my basic expectations nothing special.",
        "Fast shipping and nice packaging, very satisfied.",
        "Terrible experience, would not recommend to anyone."
    ]
    print("\n--- Demonstration Inference ---")
    for sample in sample_feedbacks:
        res = predict_sentiment(trained_pipeline, sample)
        print(f"Input: \"{sample}\"")
        print(f"Prediction: {res['sentiment'].upper()} (Confidence: {res['confidence']:.2%})\n")

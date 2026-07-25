"""
Dataset Downloader and 3-Class Sentiment Annotator.

This script fetches the Stanford IMDB Movie Reviews dataset from Hugging Face,
applies VADER (Valence Aware Dictionary and sEntiment Reasoner) compound scoring,
applies strict thresholding to extract Positive, Negative, and Neutral classes,
and exports the dataset to 'data/sentiment_dataset.csv'.
"""

import os
import pandas as pd
from datasets import load_dataset
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

# Download VADER lexicon
nltk.download('vader_lexicon', quiet=True)

# VADER compound score thresholds
POS_THRESHOLD = 0.8
NEG_THRESHOLD = -0.8
NEUTRAL_LOW = -0.3
NEUTRAL_HIGH = 0.3
N_SAMPLES_PER_CLASS = 2000


def create_dataset():
    """Download IMDB corpus, compute VADER compound scores, filter 3-class samples, and save CSV."""
    print("=" * 60)
    print("CREATING 3-CLASS CUSTOMER FEEDBACK DATASET VIA VADER SCORING")
    print("=" * 60)

    print("\nDownloading Stanford IMDB dataset...")
    raw_ds = load_dataset("stanfordnlp/imdb", split="train")
    df = pd.DataFrame(raw_ds)
    print(f"Downloaded {len(df)} reviews.")

    sia = SentimentIntensityAnalyzer()
    print("Calculating VADER compound scores...")
    df['vader_score'] = df['text'].apply(lambda txt: sia.polarity_scores(txt)['compound'])

    # Create masks
    pos_mask = df['vader_score'] >= POS_THRESHOLD
    neg_mask = df['vader_score'] <= NEG_THRESHOLD
    neutral_mask = (df['vader_score'] > NEUTRAL_LOW) & (df['vader_score'] < NEUTRAL_HIGH)

    print(f"Qualified Samples per Class:")
    print(f"  Positive (>= {POS_THRESHOLD}): {pos_mask.sum()}")
    print(f"  Negative (<= {NEG_THRESHOLD}): {neg_mask.sum()}")
    print(f"  Neutral ({NEUTRAL_LOW} to {NEUTRAL_HIGH}): {neutral_mask.sum()}")

    # Extract balanced samples
    pos_df = df[pos_mask].nlargest(N_SAMPLES_PER_CLASS, 'vader_score').copy()
    pos_df['sentiment'] = 'positive'

    neg_df = df[neg_mask].nsmallest(N_SAMPLES_PER_CLASS, 'vader_score').copy()
    neg_df['sentiment'] = 'negative'

    neutral_df = df[neutral_mask].copy()
    if len(neutral_df) > N_SAMPLES_PER_CLASS:
        neutral_df = neutral_df.sample(n=N_SAMPLES_PER_CLASS, random_state=42)
    neutral_df['sentiment'] = 'neutral'

    # Combine and shuffle
    final_df = pd.concat([pos_df, neg_df, neutral_df], ignore_index=True)
    final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"\nFinal Dataset Size: {len(final_df)} samples")
    print(final_df['sentiment'].value_counts())

    # Export to CSV
    os.makedirs('data', exist_ok=True)
    output_path = 'data/sentiment_dataset.csv'
    final_df[['text', 'sentiment']].to_csv(output_path, index=False)
    print(f"Dataset successfully saved to '{output_path}'")


if __name__ == "__main__":
    create_dataset()

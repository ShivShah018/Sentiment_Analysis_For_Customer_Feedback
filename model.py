import pandas as pd
import numpy as np
import re
import nltk
import joblib
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline

# download nltk data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('punkt_tab', quiet=True)

# sample data - took some time to collect these
positive_texts = [
    "This product is amazing, I love it!",
    "Great quality and fast shipping!",
    "Exceeded my expectations, highly recommend!",
    "Customer service was very helpful and friendly.",
    "Fantastic value for the price paid!",
    "Perfect gift for my friend, she loved it.",
    "Best thing I have purchased this year!",
    "Outstanding service and quality products!",
    "Love the design and functionality!",
    "Highly satisfied with my purchase!",
    "Will definitely order again, great experience!",
    "Amazing customer support team!",
    "Excellent product, arrived quickly!",
    "Five stars, highly recommended!",
    "Very happy with this purchase!",
    "Super fast delivery, product works great!",
    "Best online shopping experience ever!",
    "Love it! Will buy more for friends!",
]

negative_texts = [
    "Terrible experience, very disappointed.",
    "Worst purchase ever, totally waste of money.",
    "Product broke after one day, awful quality.",
    "Never buying from this company again.",
    "Complete garbage, do not buy this.",
    "Arrived damaged and customer support ignored me.",
    "Does not work as advertised, very misleading.",
    "Product is defective, requesting a refund.",
    "Terrible, the item looks nothing like the picture.",
    "Waste of time and money, very poor quality.",
    "Product stopped working after a week.",
    "Not worth the price, very disappointed.",
    "Item was missing parts, very frustrating.",
    "Product quality has gone downhill recently.",
    "Poor packaging, item arrived broken.",
    "Misleading description, product is cheaply made.",
    "Defective product, no response from seller.",
    "Terrible quality, fell apart immediately.",
]

neutral_texts = [
    "The product is okay, nothing special.",
    "Average quality, meets basic expectations.",
    "It works as described, no complaints.",
    "Standard product, does the job.",
    "It is fine for the price.",
    "Not bad, not great either.",
    "Meets my needs, nothing more nothing less.",
    "Decent product for everyday use.",
    "It is an okay product overall.",
    "Average experience, nothing memorable.",
    "Product works but could be better.",
    "It does what it is supposed to do.",
    "Fair quality for the price point.",
    "The product is acceptable.",
    "Neither impressed nor disappointed.",
    "It is a standard product, nothing unique.",
    "Works fine, no issues so far.",
    "The item is adequate for its purpose.",
    "Basic product, meets minimum requirements.",
    "It is decent but not outstanding.",
    "The product is satisfactory.",
    "Average build quality and performance.",
    "It is an ordinary product.",
    "Middle of the road quality.",
    "The product is passable.",
]

texts = positive_texts + negative_texts + neutral_texts
sentiments = (['positive'] * len(positive_texts) + 
              ['negative'] * len(negative_texts) + 
              ['neutral'] * len(neutral_texts))

print(f"Texts: {len(texts)}, Sentiments: {len(sentiments)}")

# create dataframe
data = {'text': texts, 'sentiment': sentiments}
df = pd.DataFrame(data)

# text preprocessing
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    tokens = [t for t in tokens if t not in stop_words]
    return ' '.join(tokens)

df['cleaned_text'] = df['text'].apply(preprocess_text)

# split data
X_train, X_test, y_train, y_test = train_test_split(
    df['cleaned_text'], df['sentiment'], test_size=0.15, random_state=42
)

# build pipeline - tfidf + logistic regression
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=10000, ngram_range=(1, 3), sublinear_tf=True)),
    ('classifier', LogisticRegression(max_iter=2000, random_state=42, class_weight='balanced'))
])

# train
pipeline.fit(X_train, y_train)

# evaluate
y_pred = pipeline.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.2f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# save model
joblib.dump(pipeline, 'models/sentiment_model.pkl')
joblib.dump(df, 'data/processed_data.pkl')
print("Model and data saved successfully!")

def predict_sentiment(text):
    cleaned = preprocess_text(text)
    prediction = pipeline.predict([cleaned])[0]
    probabilities = pipeline.predict_proba([cleaned])[0]
    return {
        'sentiment': prediction,
        'confidence': float(max(probabilities)),
        'probabilities': dict(zip(pipeline.classes_, probabilities.tolist()))
    }

# test it out
if __name__ == "__main__":
    test_texts = [
        "This is the best product ever!",
        "I hate this, worst experience.",
        "It is an okay product, nothing special.",
        "Pretty good, met my expectations.",
        "Terrible quality, do not buy.",
        "Average product, does the job."
    ]
    print("\n--- Test Predictions ---")
    for text in test_texts:
        result = predict_sentiment(text)
        print(f"Text: {text}")
        print(f"Sentiment: {result['sentiment']} (Confidence: {result['confidence']:.2f})\n")

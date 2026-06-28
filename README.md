# Sentiment Analysis for Customer Feedback

A machine learning project that analyzes customer feedback to determine sentiment (positive, negative, or neutral) using Natural Language Processing (NLP) techniques.

## Overview

This project uses Logistic Regression with TF-IDF vectorization to classify customer feedback as positive, negative, or neutral. It includes a Streamlit web dashboard for interactive sentiment analysis.

## Features

- **Text Preprocessing:** Lowercasing, punctuation removal, stopword removal, tokenization
- **ML Model:** Logistic Regression with TF-IDF features
- **Three-class Classification:** Positive, Negative, Neutral
- **Interactive Dashboard:** Real-time sentiment prediction with visualizations
- **Confidence Scores:** Shows prediction probabilities for each sentiment
- **Word Clouds:** Visualize common words by sentiment
- **Model Comparison:** Compare different ML algorithms
- **Prediction History:** Track past analyses

## Project Structure

```
Sentiment_Analysis_For_Customer_Feedback/
├── data/                    # Stores processed data
├── models/                  # Stores trained model
├── utils/                   # Utility scripts
├── model.py                 # Model training script
├── app.py                   # Streamlit dashboard
├── requirements.txt         # Python dependencies
├── README.md               # This file
└── REPORT.md               # Project report
```

## Installation

1. Clone the repository or download the files

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Train the model:
```bash
python model.py
```

4. Run the dashboard:
```bash
streamlit run app.py
```

## Usage

### Training the Model
```bash
python model.py
```
This will:
- Load and preprocess the dataset (61 samples)
- Train a Logistic Regression model
- Save the model to `models/sentiment_model.pkl`
- Display accuracy and classification report

### Running the Dashboard
```bash
streamlit run app.py
```
This will open a web browser with the interactive dashboard where you can:
- Enter customer feedback text
- Get instant sentiment predictions (positive/negative/neutral)
- View confidence scores and probability distributions
- See dataset statistics and visualizations
- Track prediction history
- Compare different ML models

## Dashboard Tabs

### Analyze Tab
- Real-time sentiment prediction
- Confidence score display
- Probability distribution chart
- Quick example buttons

### Visualizations Tab
- Pie chart for sentiment distribution
- Bar chart for sentiment counts
- Word clouds for positive and negative feedback
- Dataset table view

### History Tab
- Track all predictions
- View historical sentiment distribution
- Clear history option

### Model Comparison Tab
- Compare Logistic Regression, Naive Bayes, and SVM
- Accuracy comparison chart
- Best model recommendation

## Technology Stack

- **Python 3.x**
- **scikit-learn:** Machine learning algorithms
- **NLTK:** Natural language processing
- **pandas:** Data manipulation
- **Streamlit:** Web dashboard
- **Plotly:** Interactive visualizations
- **WordCloud:** Word cloud generation

## Model Performance

The model uses:
- TF-IDF Vectorizer with bigrams (1,2-gram)
- Logistic Regression classifier with balanced class weights
- 85/15 train-test split
- 61 training samples (18 positive, 18 negative, 25 neutral)

## Sample Predictions

| Input | Sentiment | Confidence |
|-------|-----------|------------|
| "This product is amazing!" | Positive | ~36% |
| "Terrible experience" | Negative | ~37% |
| "It's an okay product" | Neutral | ~56% |

## Future Improvements

- Add more training data for better accuracy
- Implement deep learning models (LSTM, Transformers)
- Add multi-language support
- Create REST API for integration
- Connect to live feedback streams
- Add trend analysis and forecasting

## License

This project is for educational purposes as part of an internship assignment.

## Author

Created as part of Sentiment Analysis internship project (Due: July 1st, 2026)

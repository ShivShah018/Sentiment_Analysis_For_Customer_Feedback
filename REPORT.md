# Sentiment Analysis for Customer Feedback
## Project Report

---

## 1. Project Overview

**Project Title:** Sentiment Analysis for Customer Feedback

**Domain:** Natural Language Processing (NLP) / Machine Learning

**Objective:** Develop a sentiment analysis system that automatically classifies customer feedback as positive, negative, or neutral using artificial intelligence.

---

## 2. Problem Statement

A company receives a large volume of customer feedback and wants to understand the sentiments expressed in the feedback. The goal is to develop a sentiment analysis system using artificial intelligence to automatically classify customer feedback as positive, negative, or neutral.

---

## 3. Objectives

1. Develop a sentiment analysis model using natural language processing
2. Implement a system to analyze and classify customer feedback
3. Provide a real-time dashboard for monitoring sentiment trends

---

## 4. Key Tasks Completed

1. **Data Collection and Preprocessing**
   - Created a dataset of 61 customer feedback samples
   - Implemented text preprocessing pipeline (lowercasing, punctuation removal, stopword removal, tokenization)

2. **Machine Learning Model Training**
   - Used Logistic Regression with TF-IDF vectorization
   - Applied bigram features (1,2-gram) for better context capture
   - Achieved 60% accuracy on 3-class classification

3. **Real-time Sentiment Classification**
   - Implemented real-time prediction API
   - Added confidence scores for each prediction
   - Supports positive, negative, and neutral classifications

4. **Dashboard Development**
   - Built interactive Streamlit dashboard
   - Added visualizations (pie charts, bar charts, word clouds)
   - Implemented prediction history tracking
   - Added model comparison feature

---

## 5. Technology Stack

| Component | Technology |
|-----------|------------|
| Programming Language | Python 3.14 |
| NLP Library | NLTK |
| Machine Learning | scikit-learn |
| Data Processing | pandas |
| Web Framework | Streamlit |
| Visualization | Plotly, Matplotlib |
| Model Persistence | joblib |

---

## 6. Project Structure

```
Sentiment_Analysis_For_Customer_Feedback/
├── data/
│   └── processed_data.pkl      # Processed dataset
├── models/
│   └── sentiment_model.pkl     # Trained ML model
├── utils/                       # Utility scripts
├── model.py                     # Model training script
├── app.py                       # Streamlit dashboard
├── requirements.txt             # Python dependencies
├── README.md                    # Project documentation
└── REPORT.md                    # This report
```

---

## 7. Methodology

### 7.1 Data Preprocessing
- **Lowercasing:** Convert all text to lowercase
- **Punctuation Removal:** Remove special characters using regex
- **Stopword Removal:** Remove common English stopwords
- **Tokenization:** Split text into individual words

### 7.2 Feature Extraction
- **TF-IDF Vectorizer:** Converts text to numerical features
- **N-gram Range:** (1,2) for capturing unigrams and bigrams
- **Max Features:** 10,000 most important features

### 7.3 Model Selection
- **Algorithm:** Logistic Regression with balanced class weights
- **Why:** Good for text classification, interpretable, fast training
- **Parameters:** max_iter=2000, class_weight='balanced'

---

## 8. Results

### 8.1 Model Performance
- **Accuracy:** 60% on test set
- **Classes:** Positive, Negative, Neutral
- **Training Samples:** 52 (85%)
- **Test Samples:** 10 (15%)

### 8.2 Classification Report
```
              precision    recall  f1-score   support

    negative       0.00      0.00      0.00         2
     neutral       0.50      1.00      0.67         4
    positive       1.00      0.50      0.67         4

    accuracy                           0.60        10
```

---

## 9. Dashboard Features

### 9.1 Analyze Tab
- Real-time sentiment prediction
- Confidence score display
- Probability distribution chart
- Quick example buttons

### 9.2 Visualizations Tab
- Pie chart for sentiment distribution
- Bar chart for sentiment counts
- Word clouds for positive and negative feedback
- Dataset table view

### 9.3 History Tab
- Track all predictions
- View historical sentiment distribution
- Clear history option

### 9.4 Model Comparison Tab
- Compare Logistic Regression, Naive Bayes, and SVM
- Accuracy comparison chart
- Best model recommendation

---

## 10. How to Use

### 10.1 Installation
```bash
pip install -r requirements.txt
```

### 10.2 Train the Model
```bash
python model.py
```

### 10.3 Run the Dashboard
```bash
streamlit run app.py
```

---

## 11. Future Improvements

1. **Expand Dataset:** Add more training samples for better accuracy
2. **Deep Learning:** Implement LSTM or Transformer-based models
3. **Multi-language Support:** Add support for other languages
4. **API Endpoint:** Create REST API for integration
5. **Real-time Data:** Connect to live feedback streams
6. **Advanced Analytics:** Add trend analysis and forecasting

---

## 12. Conclusion

The project successfully implements a sentiment analysis system for customer feedback with:
- NLP-based text preprocessing
- Machine learning classification (positive/negative/neutral)
- Interactive dashboard for real-time analysis
- Visualization of sentiment trends

The system provides actionable insights for improving customer satisfaction through automated sentiment analysis.

---

**Project Completion Date:** June 28, 2026

**Internship Provider:** VAIDSYS Technologies

**Domain:** Sentiment Analysis

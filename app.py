"""
Streamlit Web Application for Interactive Sentiment Analysis.

Provides real-time feedback classification, dataset analytics, word clouds,
prediction history tracking, and multi-model benchmark evaluation.
"""

import os
import re
import joblib
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from wordcloud import WordCloud

# NLTK dependencies download
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('punkt_tab', quiet=True)


def preprocess_text(text: str) -> str:
    """Clean and tokenize feedback text."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    tokens = [t for t in tokens if t not in stop_words]
    return ' '.join(tokens)


@st.cache_resource
def load_model_artifacts():
    """Load serialized model pipeline and processed dataframe."""
    model_path = 'models/sentiment_model.pkl'
    data_path = 'data/processed_data.pkl'

    if not os.path.exists(model_path) or not os.path.exists(data_path):
        return None, None

    try:
        pipeline = joblib.load(model_path)
        df = joblib.load(data_path)
        return pipeline, df
    except Exception as e:
        st.error(f"Error loading model artifacts: {e}")
        return None, None


def predict_sentiment(pipeline, text: str) -> dict:
    """Generate prediction label, confidence score, and probability map."""
    cleaned = preprocess_text(text)
    prediction = pipeline.predict([cleaned])[0]
    probabilities = pipeline.predict_proba([cleaned])[0]
    return {
        'sentiment': prediction,
        'confidence': float(max(probabilities)),
        'probabilities': dict(zip(pipeline.classes_, probabilities.tolist()))
    }


def create_pie_chart(df: pd.DataFrame) -> go.Figure:
    """Generate Plotly pie chart of sentiment distribution."""
    counts = df['sentiment'].value_counts()
    fig = px.pie(
        values=counts.values,
        names=counts.index,
        title='Sentiment Distribution',
        color=counts.index,
        color_discrete_map={'positive': '#2ecc71', 'negative': '#e74c3c', 'neutral': '#f39c12'},
        hole=0.35
    )
    fig.update_traces(textposition='inside', textinfo='percent+label')
    fig.update_layout(height=380, margin=dict(t=40, b=20, l=20, r=20))
    return fig


def create_bar_chart(df: pd.DataFrame) -> go.Figure:
    """Generate Plotly bar chart of sentiment class counts."""
    counts = df['sentiment'].value_counts()
    fig = px.bar(
        x=counts.index,
        y=counts.values,
        title='Sentiment Sample Counts',
        labels={'x': 'Sentiment Class', 'y': 'Total Samples'},
        color=counts.index,
        color_discrete_map={'positive': '#2ecc71', 'negative': '#e74c3c', 'neutral': '#f39c12'}
    )
    fig.update_layout(height=380, margin=dict(t=40, b=20, l=20, r=20))
    return fig


def create_probability_chart(probabilities: dict) -> go.Figure:
    """Generate probability breakdown bar chart for single prediction."""
    classes = list(probabilities.keys())
    values = list(probabilities.values())
    colors = ['#2ecc71' if c == 'positive' else '#e74c3c' if c == 'negative' else '#f39c12' for c in classes]

    fig = go.Figure(data=[
        go.Bar(
            x=classes,
            y=values,
            marker_color=colors,
            text=[f"{v:.1%}" for v in values],
            textposition='auto'
        )
    ])
    fig.update_layout(
        title='Prediction Probability Distribution',
        xaxis_title='Sentiment Class',
        yaxis_title='Probability',
        yaxis=dict(range=[0, 1.05]),
        height=320,
        margin=dict(t=40, b=20, l=20, r=20)
    )
    return fig


def create_wordcloud_fig(texts: list, title: str):
    """Generate Matplotlib WordCloud figure."""
    combined = ' '.join(texts)
    wc = WordCloud(width=800, height=400, background_color='white', colormap='viridis').generate(combined)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    ax.set_title(title, fontsize=16, pad=12)
    plt.tight_layout()
    return fig


def compare_models(df: pd.DataFrame) -> dict:
    """Train and benchmark Logistic Regression, Naive Bayes, and Linear SVM."""
    X_train, X_test, y_train, y_test = train_test_split(
        df['cleaned_text'], df['sentiment'], test_size=0.2, random_state=42
    )

    models = {
        'Logistic Regression': Pipeline([
            ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
            ('clf', LogisticRegression(max_iter=1000, random_state=42))
        ]),
        'Linear SVM': Pipeline([
            ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
            ('clf', LinearSVC(max_iter=1000, random_state=42))
        ]),
        'Multinomial Naive Bayes': Pipeline([
            ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
            ('clf', MultinomialNB())
        ])
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        results[name] = {'accuracy': acc, 'model': model}

    return results


def main():
    st.set_page_config(
        page_title="Sentiment Analysis Dashboard",
        page_icon="📊",
        layout="wide"
    )

    st.title("📊 Customer Feedback Sentiment Analysis")
    st.markdown(
        "Production-grade Machine Learning system for automated customer feedback sentiment classification "
        "built with **TF-IDF Vectorization** and **Logistic Regression**."
    )
    st.markdown("---")

    pipeline, df = load_model_artifacts()

    if pipeline is None or df is None:
        st.warning(
            "⚠️ Trained model artifacts not found! Please run `python model.py` first to generate models."
        )
        st.stop()

    if 'history' not in st.session_state:
        st.session_state.history = []

    tab1, tab2, tab3, tab4 = st.tabs([
        "🔍 Analyze Feedback",
        "📈 Dataset Visualizations",
        "📝 Prediction History",
        "⚖️ Model Benchmarks"
    ])

    with tab1:
        col1, col2 = st.columns([2, 1])

        with col1:
            st.subheader("Real-Time Sentiment Analysis")
            user_input = st.text_area(
                "Enter Customer Feedback:",
                placeholder="Type or paste customer review text here...",
                height=150
            )

            if st.button("Analyze Sentiment", type="primary"):
                if user_input.strip():
                    result = predict_sentiment(pipeline, user_input)
                    st.subheader("Analysis Results")

                    color_map = {'positive': 'green', 'negative': 'red', 'neutral': 'orange'}
                    sent_color = color_map.get(result['sentiment'], 'blue')

                    st.markdown(f"**Predicted Sentiment:** :{sent_color}[**{result['sentiment'].upper()}**]")
                    st.markdown(f"**Model Confidence:** **{result['confidence']:.2%}**")

                    st.plotly_chart(create_probability_chart(result['probabilities']))

                    st.session_state.history.append({
                        'text': user_input,
                        'sentiment': result['sentiment'],
                        'confidence': result['confidence']
                    })
                else:
                    st.warning("Please enter feedback text before clicking analyze.")

        with col2:
            st.subheader("Dataset Summary")
            st.metric("Total Cleaned Samples", f"{len(df):,}")
            st.metric("Positive Samples", f"{len(df[df['sentiment'] == 'positive']):,}")
            st.metric("Negative Samples", f"{len(df[df['sentiment'] == 'negative']):,}")
            st.metric("Neutral Samples", f"{len(df[df['sentiment'] == 'neutral']):,}")

            st.markdown("---")
            st.subheader("Quick Examples")
            examples = [
                "This product exceeded all my expectations! Outstanding quality.",
                "Terrible customer service and defective product. Very angry.",
                "The product arrived on time and functions as described.",
                "Average quality, works fine but nothing extraordinary."
            ]
            for idx, ex in enumerate(examples):
                if st.button(f"Example {idx+1}: {ex[:30]}...", key=f"ex_{idx}"):
                    res = predict_sentiment(pipeline, ex)
                    st.info(f"**Input:** \"{ex}\"\n\n**Prediction:** {res['sentiment'].upper()} ({res['confidence']:.2%})")
                    st.session_state.history.append({
                        'text': ex,
                        'sentiment': res['sentiment'],
                        'confidence': res['confidence']
                    })

    with tab2:
        st.subheader("Dataset Exploratory Analytics")
        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.plotly_chart(create_pie_chart(df))
        with chart_col2:
            st.plotly_chart(create_bar_chart(df))

        st.markdown("---")
        st.subheader("Sentiment Word Clouds")
        wc_col1, wc_col2 = st.columns(2)

        with wc_col1:
            pos_texts = df[df['sentiment'] == 'positive']['cleaned_text'].tolist()
            if pos_texts:
                st.pyplot(create_wordcloud_fig(pos_texts, "Positive Feedback Vocabulary"))

        with wc_col2:
            neg_texts = df[df['sentiment'] == 'negative']['cleaned_text'].tolist()
            if neg_texts:
                st.pyplot(create_wordcloud_fig(neg_texts, "Negative Feedback Vocabulary"))

        st.markdown("---")
        st.subheader("Sample Dataset View")
        st.dataframe(df[['text', 'sentiment']].head(25))

    with tab3:
        st.subheader("Prediction History Log")
        if st.session_state.history:
            history_df = pd.DataFrame(st.session_state.history)
            st.dataframe(history_df)

            h_col1, h_col2 = st.columns(2)
            with h_col1:
                st.plotly_chart(create_bar_chart(history_df))
            with h_col2:
                if len(history_df) > 1:
                    st.plotly_chart(create_pie_chart(history_df))

            if st.button("Clear Prediction History"):
                st.session_state.history = []
                st.rerun()
        else:
            st.info("No predictions recorded yet in this session. Analyze text in Tab 1 to build history.")

    with tab4:
        st.subheader("Multi-Model Benchmark Comparison")
        st.markdown(
            "Evaluate machine learning classifiers on an 80/20 train-test split using a 5,000 max-feature TF-IDF vectorizer."
        )

        if st.button("Run Benchmark Suite", type="primary"):
            with st.spinner("Training and evaluating algorithms..."):
                bench_results = compare_models(df)

            results_df = pd.DataFrame([
                {'Model Architecture': name, 'Test Accuracy': data['accuracy']}
                for name, data in bench_results.items()
            ]).sort_values('Test Accuracy', ascending=False)

            fig = px.bar(
                results_df,
                x='Model Architecture',
                y='Test Accuracy',
                title='Model Accuracy Comparison',
                color='Model Architecture',
                color_discrete_sequence=['#3498db', '#2ecc71', '#e74c3c'],
                text=[f"{v:.2%}" for v in results_df['Test Accuracy']]
            )
            fig.update_layout(height=400, yaxis=dict(range=[0, 1.05]))
            st.plotly_chart(fig)

            st.dataframe(results_df)

            top_model = results_df.iloc[0]['Model Architecture']
            top_acc = results_df.iloc[0]['Test Accuracy']
            st.success(f"🏆 Top Performing Model: **{top_model}** with **{top_acc:.2%}** Test Accuracy")

    st.markdown("---")
    st.markdown("Customer Feedback Sentiment Analysis Project | Built with Streamlit & Scikit-Learn")


if __name__ == "__main__":
    main()

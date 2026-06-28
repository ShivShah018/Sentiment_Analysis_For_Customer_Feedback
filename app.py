import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline

# nltk downloads
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('punkt_tab', quiet=True)

# same preprocessing as model.py
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    tokens = [t for t in tokens if t not in stop_words]
    return ' '.join(tokens)

@st.cache_resource
def load_model():
    try:
        pipeline = joblib.load('models/sentiment_model.pkl')
        df = joblib.load('data/processed_data.pkl')
        return pipeline, df
    except FileNotFoundError:
        st.error("Model not found! Please run model.py first to train the model.")
        return None, None

def predict_sentiment(pipeline, text):
    cleaned = preprocess_text(text)
    prediction = pipeline.predict([cleaned])[0]
    probabilities = pipeline.predict_proba([cleaned])[0]
    return {
        'sentiment': prediction,
        'confidence': float(max(probabilities)),
        'probabilities': dict(zip(pipeline.classes_, probabilities.tolist()))
    }

# charts
def create_pie_chart(df):
    sentiment_counts = df['sentiment'].value_counts()
    fig = px.pie(
        values=sentiment_counts.values,
        names=sentiment_counts.index,
        title='Sentiment Distribution',
        color=sentiment_counts.index,
        color_discrete_map={'positive': '#2ecc71', 'negative': '#e74c3c', 'neutral': '#f39c12'},
        hole=0.3
    )
    fig.update_traces(textposition='inside', textinfo='percent+label')
    fig.update_layout(height=400)
    return fig

def create_bar_chart(df):
    sentiment_counts = df['sentiment'].value_counts()
    fig = px.bar(
        x=sentiment_counts.index,
        y=sentiment_counts.values,
        title='Sentiment Count',
        labels={'x': 'Sentiment', 'y': 'Count'},
        color=sentiment_counts.index,
        color_discrete_map={'positive': '#2ecc71', 'negative': '#e74c3c', 'neutral': '#f39c12'}
    )
    fig.update_layout(height=400)
    return fig

def create_probability_chart(probabilities):
    fig = go.Figure(data=[
        go.Bar(
            x=list(probabilities.keys()),
            y=list(probabilities.values()),
            marker_color=['#2ecc71' if k == 'positive' else '#e74c3c' if k == 'negative' else '#f39c12' for k in probabilities.keys()]
        )
    ])
    fig.update_layout(
        title='Prediction Probabilities',
        xaxis_title='Sentiment',
        yaxis_title='Probability',
        yaxis=dict(range=[0, 1]),
        height=300
    )
    return fig

def create_wordcloud(texts, title):
    combined_text = ' '.join(texts)
    wordcloud = WordCloud(width=800, height=400, background_color='white', colormap='viridis').generate(combined_text)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.axis('off')
    ax.set_title(title, fontsize=16)
    return fig

def compare_models(df):
    X_train, X_test, y_train, y_test = train_test_split(
        df['cleaned_text'], df['sentiment'], test_size=0.2, random_state=42
    )
    
    # different models to try
    models = {
        'Logistic Regression': Pipeline([
            ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
            ('clf', LogisticRegression(max_iter=1000, random_state=42))
        ]),
        'Naive Bayes': Pipeline([
            ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
            ('clf', MultinomialNB())
        ]),
        'SVM': Pipeline([
            ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
            ('clf', LinearSVC(max_iter=1000, random_state=42))
        ])
    }
    
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        results[name] = {'accuracy': accuracy, 'model': model}
    
    return results

def main():
    st.set_page_config(
        page_title="Sentiment Analysis Dashboard",
        page_icon="📊",
        layout="wide"
    )

    st.title("📊 Customer Feedback Sentiment Analysis")
    st.markdown("---")

    pipeline, df = load_model()

    if pipeline is None or df is None:
        st.stop()

    # session state for history
    if 'history' not in st.session_state:
        st.session_state.history = []

    tab1, tab2, tab3, tab4 = st.tabs(["🔍 Analyze", "📈 Visualizations", "📝 History", "⚖️ Model Comparison"])

    with tab1:
        col1, col2 = st.columns([2, 1])

        with col1:
            st.subheader("Analyze Your Feedback")
            user_input = st.text_area(
                "Enter customer feedback:",
                placeholder="Type or paste customer feedback here...",
                height=150
            )

            if st.button("Analyze Sentiment", type="primary"):
                if user_input.strip():
                    result = predict_sentiment(pipeline, user_input)

                    st.subheader("Results")
                    color_map = {'positive': 'green', 'negative': 'red', 'neutral': 'orange'}
                    sentiment_color = color_map.get(result['sentiment'], 'blue')
                    st.markdown(f"**Sentiment:** :{sentiment_color}[{result['sentiment'].upper()}]")
                    st.markdown(f"**Confidence:** {result['confidence']:.2%}")

                    st.plotly_chart(create_probability_chart(result['probabilities']), use_container_width=True)

                    # save to history
                    st.session_state.history.append({
                        'text': user_input,
                        'sentiment': result['sentiment'],
                        'confidence': result['confidence']
                    })
                else:
                    st.warning("Please enter some text to analyze.")

        with col2:
            st.subheader("Dataset Statistics")
            st.metric("Total Samples", len(df))
            st.metric("Positive", len(df[df['sentiment'] == 'positive']))
            st.metric("Negative", len(df[df['sentiment'] == 'negative']))

            st.subheader("Try Examples")
            examples = [
                "This product is amazing, I love it!",
                "Terrible experience, very disappointed.",
                "Great quality and fast shipping!",
                "Worst purchase ever, totally waste of money."
            ]
            for example in examples:
                if st.button(f"Try: {example}", key=example):
                    result = predict_sentiment(pipeline, example)
                    st.info(f"**{example}** → {result['sentiment'].upper()} ({result['confidence']:.2%})")
                    st.session_state.history.append({
                        'text': example,
                        'sentiment': result['sentiment'],
                        'confidence': result['confidence']
                    })

    with tab2:
        st.subheader("Dataset Visualizations")
        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.plotly_chart(create_pie_chart(df), use_container_width=True)
        with chart_col2:
            st.plotly_chart(create_bar_chart(df), use_container_width=True)

        st.markdown("---")
        st.subheader("Word Clouds by Sentiment")
        wc_col1, wc_col2 = st.columns(2)

        with wc_col1:
            positive_texts = df[df['sentiment'] == 'positive']['cleaned_text'].tolist()
            if positive_texts:
                fig = create_wordcloud(positive_texts, "Positive Feedback")
                st.pyplot(fig)

        with wc_col2:
            negative_texts = df[df['sentiment'] == 'negative']['cleaned_text'].tolist()
            if negative_texts:
                fig = create_wordcloud(negative_texts, "Negative Feedback")
                st.pyplot(fig)

        st.markdown("---")
        st.subheader("Dataset Table")
        st.dataframe(df[['text', 'sentiment']].head(20), use_container_width=True)

    with tab3:
        st.subheader("Prediction History")
        if st.session_state.history:
            history_df = pd.DataFrame(st.session_state.history)
            st.dataframe(history_df, use_container_width=True)

            hist_col1, hist_col2 = st.columns(2)
            with hist_col1:
                st.plotly_chart(create_bar_chart(history_df), use_container_width=True)
            with hist_col2:
                if len(history_df) > 1:
                    st.plotly_chart(create_pie_chart(history_df), use_container_width=True)

            if st.button("Clear History"):
                st.session_state.history = []
                st.rerun()
        else:
            st.info("No predictions yet. Analyze some feedback to see history!")

    with tab4:
        st.subheader("Model Comparison")
        st.info("Comparing Logistic Regression, Naive Bayes, and SVM on the dataset...")

        if st.button("Run Comparison", type="primary"):
            with st.spinner("Training models..."):
                results = compare_models(df)

            results_df = pd.DataFrame([
                {'Model': name, 'Accuracy': data['accuracy']}
                for name, data in results.items()
            ]).sort_values('Accuracy', ascending=False)

            fig = px.bar(
                results_df,
                x='Model',
                y='Accuracy',
                title='Model Accuracy Comparison',
                color='Model',
                color_discrete_sequence=['#3498db', '#2ecc71', '#e74c3c']
            )
            fig.update_layout(height=400, yaxis=dict(range=[0, 1]))
            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(results_df, use_container_width=True)

            best_model_name = results_df.iloc[0]['Model']
            best_accuracy = results_df.iloc[0]['Accuracy']
            st.success(f"Best Model: **{best_model_name}** with **{best_accuracy:.2%}** accuracy")

    st.markdown("---")
    st.markdown("Built with Streamlit | Sentiment Analysis Project")

if __name__ == "__main__":
    main()

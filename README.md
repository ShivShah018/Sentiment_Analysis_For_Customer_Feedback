# Sentiment Analysis for Customer Feedback

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2%2B-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-3.8%2B-150458?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-1.20%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

A production-grade Machine Learning and Natural Language Processing (NLP) system that automatically analyzes customer feedback and classifies text sentiment into three distinct classes (**Positive**, **Negative**, and **Neutral**). The project features an end-to-end NLP pipeline, sublinear TF-IDF vectorization, model benchmarking, and an interactive web dashboard built with Streamlit.

---

## 📌 Project Overview

Understanding customer feedback at scale is vital for modern businesses to improve products, customer experience, and retention. This project delivers a production-quality sentiment classification system designed to process raw feedback text, execute linguistic preprocessing, extract n-gram TF-IDF representations, and predict sentiment probabilities in real-time.

Key highlights of this implementation:
- **Real-World Dataset**: Built from 5,438 curated feedback samples with scientifically derived sentiment labels via VADER thresholding.
- **Robust NLP Pipeline**: Includes text normalization, punctuation stripping, word tokenization, and stop-word filtering using NLTK.
- **Feature Engineering**: Advanced sublinear TF-IDF vectorization capturing unigrams, bigrams, and trigrams up to 10,000 features.
- **Balanced Machine Learning Classifier**: Logistic Regression with balanced class weights achieving **~85% overall test accuracy**.
- **Model Comparison Benchmarks**: Built-in benchmark suite evaluating Logistic Regression, Linear SVM, and Multinomial Naive Bayes.
- **Interactive Streamlit Dashboard**: Web UI for single/batch text analysis, probability visualization, word cloud generation, and prediction history tracking.

---

## ✨ Features

- **Text Cleaning & Preprocessing**: Automated pipeline converting raw text to clean tokenized sequences.
- **Three-Class Sentiment Classification**: Classifies feedback into `Positive`, `Negative`, or `Neutral`.
- **Confidence Scoring**: Returns predicted class along with confidence percentage and full probability distributions across all 3 classes.
- **Interactive Web Interface**:
  - **Analyze Tab**: Live sentiment inference with confidence metrics and probability charts.
  - **Visualizations Tab**: Dataset breakdown (Pie & Bar charts), interactive data tables, and sentiment-specific word clouds.
  - **History Tab**: Session-based prediction logging with downloadable analytics.
  - **Model Benchmarks Tab**: On-demand retraining and side-by-side accuracy benchmarking across algorithms.
- **Model Persistence**: Serialized model artifacts (`.pkl`) for instant production inference without retraining.

---

## 🛠️ Technology Stack

| Domain | Technology / Library | Purpose |
|---|---|---|
| **Language** | Python 3.10+ | Core programming environment |
| **NLP & Preprocessing** | NLTK (Tokenizer, Stopwords, VADER) | Text tokenization, stop-word removal, sentiment thresholding |
| **Machine Learning** | scikit-learn | TF-IDF vectorization, Logistic Regression, LinearSVC, Naive Bayes |
| **Data Manipulation** | Pandas, NumPy | Data cleaning, filtering, matrix operations |
| **Dataset Source** | Hugging Face (`datasets` library) | Stanford IMDB Movie Reviews dataset extraction |
| **Web Dashboard** | Streamlit | Interactive web application UI |
| **Data Visualization** | Plotly Express & Graph Objects, WordCloud, Matplotlib | Dynamic charts, probability distribution graphs, word clouds |
| **Model Persistence** | Joblib | Model serialization and deserialization |

---

## 📊 Dataset & Labeling Methodology

### Dataset Statistics

| Parameter | Value |
|---|---|
| **Original Dataset Source** | Stanford IMDB Movie Reviews Dataset (`stanfordnlp/imdb`) |
| **Total Filtered Samples** | **5,438** samples |
| **Classes** | 3 (`Positive`, `Negative`, `Neutral`) |
| **Positive Samples** | 2,000 (36.8%) |
| **Negative Samples** | 2,000 (36.8%) |
| **Neutral Samples** | 1,438 (26.4%) |
| **Train / Test Split** | 85% Train (**4,622** samples) / 15% Test (**816** samples), Stratified |

### Scientific 3-Class Labeling via VADER

The source IMDB dataset is natively binary. To construct a valid 3-class customer feedback dataset without artificial text-length heuristics, we applied **VADER (Valence Aware Dictionary and sEntiment Reasoner)** (Hutto & Gilbert, 2014) compound score thresholds:

```
                  VADER Compound Score Range [-1.0 to +1.0]
┌──────────────────────┬───────────────────────────────┬──────────────────────┐
│  Negative (<= -0.8)  │   Neutral (-0.3 to +0.3)      │  Positive (>= +0.8)  │
│  Strong Negative     │   Ambiguous / Mixed Signal    │  Strong Positive     │
└──────────────────────┴───────────────────────────────┴──────────────────────┘
```

1. **Positive (`compound >= 0.8`)**: High-confidence positive expressions (top 2,000 samples).
2. **Negative (`compound <= -0.8`)**: High-confidence negative expressions (top 2,000 samples).
3. **Neutral (`-0.3 < compound < 0.3`)**: Genuinely ambiguous or mixed-sentiment reviews (1,438 samples).

*Academic Justification*: VADER compound scores near zero reflect balanced positive and negative valences within the review text. This creates a realistic neutral class grounded in linguistic sentiment theory rather than synthetic shortcuts.

---

## 🏗️ Project Architecture & Pipeline

### System Architecture

```
┌─────────────────┐    ┌────────────────────┐    ┌───────────────────────┐
│ Stanford IMDB   │───>│ download_data.py   │───>│ data/                 │
│ Dataset (25k)   │    │ VADER Thresholding │    │ sentiment_dataset.csv │
└─────────────────┘    └────────────────────┘    └───────────┬───────────┘
                                                             │
                                                             ▼
┌─────────────────┐    ┌────────────────────┐    ┌───────────────────────┐
│ models/         │<───│ model.py           │<───│ NLP Preprocessing     │
│ sentiment_model │    │ TF-IDF + Logistic  │    │ Lowercase, Regex,     │
│ .pkl            │    │ Regression (85/15) │    │ Tokenize, Stopwords   │
└────────┬────────┘    └────────────────────┘    └───────────────────────┘
         │
         ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Streamlit Web Application (app.py)                                     │
│  ├── Tab 1: Live Sentiment Analysis & Confidence Distribution          │
│  ├── Tab 2: Interactive Visualizations & Sentiment Word Clouds        │
│  ├── Tab 3: Prediction History Log & Summary Metrics                   │
│  └── Tab 4: Multi-Model Benchmark (LogReg vs Naive Bayes vs Linear SVM) │
└────────────────────────────────────────────────────────────────────────┘
```

### NLP & Feature Extraction Pipeline

1. **Text Normalization**: Convert raw text to lower case.
2. **Noise Reduction**: Strip non-alphabetic characters using regular expressions (`[^a-zA-Z\s]`).
3. **Tokenization**: Divide text into individual token lists using NLTK `word_tokenize`.
4. **Stop-word Removal**: Filter out uninformative English stop words.
5. **Sublinear TF-IDF Vectorization**:
   - `max_features`: 10,000
   - `ngram_range`: (1, 3) (Unigrams, Bigrams, Trigrams)
   - `sublinear_tf`: Enabled (`1 + log(tf)`) to temper the effect of high-frequency words.

---

## 📈 Model Performance & Evaluation

### Final Model: Logistic Regression (`class_weight='balanced'`)

The production pipeline achieves an overall test accuracy of **85.05% (~85%)** on the 816-sample held-out stratified test set.

| Metric | Overall Value |
|---|---|
| **Test Accuracy** | **0.85 (85.05%)** |
| **Macro Average Precision** | 0.84 |
| **Macro Average Recall** | 0.84 |
| **Macro Average F1-Score** | 0.84 |
| **Weighted Average Precision** | 0.85 |
| **Weighted Average Recall** | 0.85 |
| **Weighted Average F1-Score** | 0.85 |

### Detailed Classification Report

| Class | Precision | Recall | F1-Score | Support (Test Samples) |
|---|---|---|---|---|
| **Negative** | 0.84 | 0.87 | **0.85** | 300 |
| **Neutral** | 0.77 | 0.75 | **0.76** | 216 |
| **Positive** | 0.92 | 0.90 | **0.91** | 300 |

### Key Performance Findings
- **Positive Sentiment**: Highest performance (F1 = **0.91**), driven by strong, distinct vocabulary signals.
- **Negative Sentiment**: Robust performance (F1 = **0.85**), effectively identifying dissatisfaction patterns.
- **Neutral Sentiment**: Solid performance (F1 = **0.76**), accounting for the linguistic complexity of ambiguous text.

### Model Benchmarking Suite (Interactive App Tab)

| Algorithm | Vectorizer Configuration | Accuracy | Description |
|---|---|---|---|
| **Logistic Regression (Production)** | TF-IDF (1-2 ngrams, 5k features) | **87.41%** | Best generalization, calibrated probability outputs |
| **Linear SVM (`LinearSVC`)** | TF-IDF (1-2 ngrams, 5k features) | **86.49%** | Strong linear decision boundary, high computational speed |
| **Multinomial Naive Bayes** | TF-IDF (1-2 ngrams, 5k features) | **71.88%** | Fast baseline; assumes feature independence |

---

## 🖼️ Web Dashboard Preview & Screenshots

### 1. Real-Time Feedback Analysis (`Analyze` Tab)
![Analyze Tab](assets/screenshots/analyze_tab.png)

### 2. Dataset Analytics & Word Clouds (`Visualizations` Tab)
![Visualizations Tab](assets/screenshots/visualizations_tab.png)

### 3. Model Benchmark Suite (`Model Benchmarks` Tab)
![Model Comparison Tab](assets/screenshots/model_comparison_tab.png)

---

## 📁 Repository Structure

```
Sentiment_Analysis_For_Customer_Feedback/
├── assets/
│   └── screenshots/
│       ├── analyze_tab.png            # Interactive prediction interface screenshot
│       ├── visualizations_tab.png     # Dataset analytics & word clouds screenshot
│       └── model_comparison_tab.png   # Benchmark evaluation suite screenshot
├── data/
│   ├── sentiment_dataset.csv          # Generated 3-class dataset (5,438 samples)
│   └── processed_data.pkl             # Cleaned dataframe checkpoint
├── models/
│   └── sentiment_model.pkl            # Serialized production TF-IDF + LogReg pipeline
├── app.py                             # Interactive Streamlit Web Application
├── model.py                           # Main model training and evaluation script
├── download_data.py                   # Dataset extraction and VADER 3-class labeling script
├── requirements.txt                   # Dependencies and pinned versions
├── .gitignore                         # Version control exclusions
├── LICENSE                            # MIT License file
├── README.md                          # Comprehensive project documentation
└── REPORT.md                          # Technical project report & ML analysis
```

---

## ⚙️ Installation & Usage

### Prerequisites
- Python 3.10+ installed
- Git installed

### 1. Clone & Set Up Environment

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/Sentiment_Analysis_For_Customer_Feedback.git
cd Sentiment_Analysis_For_Customer_Feedback

# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Download and Label Dataset
Generate the 3-class dataset from IMDB using VADER thresholding:

```bash
python download_data.py
```

### 3. Train & Evaluate Model
Train the sublinear TF-IDF + Logistic Regression pipeline:

```bash
python model.py
```

### 4. Launch Interactive Streamlit Dashboard

```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## ⚠️ Limitations

1. **Bag-of-Words Limitation**: TF-IDF ignores word order and syntactic negation context (e.g., `"not good at all"`).
2. **Domain Shift**: Trained on movie reviews; domain-specific feedback (e.g. medical, technical, or financial jargon) may require fine-tuning.
3. **Imbalanced Neutral Class**: The neutral class contains 1,438 samples vs 2,000 each for positive and negative due to strict VADER score filtering.

---

## 🔮 Future Improvements

1. **Domain-Specific Fine-Tuning**: Collect actual e-commerce customer reviews (e.g., Amazon, Yelp) to adapt to commercial domains.
2. **Transformer Integration**: Fine-tune pre-trained Transformer architectures (`distilbert-base-uncased` or `roberta-base`) for contextual nuance.
3. **Hyperparameter Optimization**: Incorporate `GridSearchCV` / `Optuna` for automated parameter tuning of C and solver options.
4. **REST API Deployment**: Wrap the model in FastAPI with Docker containerization for production RESTful integration.
5. **MLOps Tracking**: Add MLflow for experiment tracking and model lineage registry.

---

## 📜 References

1. Hutto, C.J. & Gilbert, E. (2014). VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. *Proceedings of the International AAAI Conference on Web and Social Media*, 8(1), 216-225.
2. Maas, A.L., Daly, R.E., Pham, P.T., Huang, D., Ng, A.Y., & Potts, C. (2011). Learning Word Vectors for Sentiment Analysis. *ACL*.
3. Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825-2830.

---

## 👤 Author & Contact

- **Author**: Shivam Shah ([shivamshah200408@gmail.com](mailto:shivamshah200408@gmail.com))
- **Target Applications**: Machine Learning Engineer / Internship Applications (HyperVerge)
- **License**: Released under the [MIT License](LICENSE).

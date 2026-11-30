# 🐦 Twitter Sentiment Analysis

An end-to-end Machine Learning and Natural Language Processing (NLP) system designed to analyze and classify the sentiment of entity-directed tweets into four distinct categories: **Positive**, **Negative**, **Neutral**, and **Irrelevant**. 

This repository features exploratory data analysis, high-speed text preprocessing with **spaCy**, dual-channel feature engineering (combining **TF-IDF** text representations with **One-Hot Encoded entity contexts**), model benchmarking (**Logistic Regression** vs. **Linear Support Vector Classifier**), and a packaged deployment pipeline (`twitter_sentiment_pipeline.pkl`) ready for real-time inference.

---

## 📌 Table of Contents

- [Overview & Objectives](#-overview--objectives)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Dataset Overview](#-dataset-overview)
- [Data Preprocessing & NLP Pipeline](#-data-preprocessing--nlp-pipeline)
- [Feature Engineering & Representation](#-feature-engineering--representation)
- [Model Training & Evaluation](#-model-training--evaluation)
  - [Performance Comparison](#performance-comparison)
  - [Detailed Classification Reports](#detailed-classification-reports)
- [Project Directory Structure](#-project-directory-structure)
- [Installation & Setup](#-installation--setup)
- [Usage Guide](#-usage-guide)
  - [1. Running the Jupyter Notebook](#1-running-the-jupyter-notebook)
  - [2. Using the Pre-Trained Pipeline for Inference](#2-using-the-pre-trained-pipeline-for-inference)
- [Key Findings & Insights](#-key-findings--insights)
- [Future Enhancements](#-future-enhancements)
- [License & Acknowledgments](#-license--acknowledgments)

---

## 🎯 Overview & Objectives

In social media monitoring, brand perception is directly tied to user sentiment. However, tweets often contain slang, typos, emojis, and entity-specific connotations. The objective of this project is to:

1. Clean and normalize noisy Twitter text using regular expressions and spaCy.
2. Incorporate brand/entity information as an auxiliary feature to improve context-aware sentiment classification.
3. Prevent data leakage by fitting encoders and vectorizers strictly on training data splits.
4. Train and benchmark lightweight, high-performance classifiers for multi-class sentiment detection.
5. Serialize the complete pre-fitted pipeline bundle into a single standalone artifact for rapid production deployment.

---

## 🚀 Key Features

- **Entity-Aware Sentiment Modeling**: Combines tweet semantics with target entity identifiers to capture domain context (e.g., gaming brands vs. tech services).
- **High-Throughput Text Preprocessing**: Utilizes `spaCy`'s `nlp.pipe` with disabled parser/NER components for fast, batch-oriented tokenization and stopword elimination.
- **Leakage-Free Feature Engineering**: Identifies top entities, TF-IDF vocabulary, and encoders strictly on the training partition ($80/20$ stratified split).
- **Dual-Channel Feature Concatenation**: Merges high-dimensional sparse TF-IDF matrices ($10,000$ features) with entity one-hot vectors ($10$ features) via `scipy.sparse.hstack`.
- **Benchmarked Classifiers**: Compares Logistic Regression against Linear Support Vector Classifier (LinearSVC), achieving up to **78.62% test accuracy**.
- **Self-Contained Deployment Pipeline**: Saved pipeline bundle (`twitter_sentiment_pipeline.pkl`) includes model, vectorizer, entity encoder, sentiment mapping, and entity lookup table.

---

## 🏗 System Architecture

```mermaid
flowchart TD
    A["Raw Twitter Training Data\n(twitter_training.csv)"] --> B["Data Cleaning\n- Drop Missing Tweet Content\n- Check Data Integrity"]
    B --> C["EDA\n- Entity Distribution\n- Sentiment Distribution"]
    C --> D["Text Preprocessing\n- Lowercase & Regex Cleaning\n- Stopword Removal (spaCy)"]
    D --> E["Stratified Train-Test Split\n(80% Train / 20% Test)"]
    
    subgraph FeatureEngineering ["Feature Engineering (Fit on Train, Transform Test)"]
        E --> F1["Top 9 Entities Mapping\n+ 'Other' (0-9)"]
        F1 --> F2["One-Hot Encoding\n(10 Entity Features)"]
        E --> G1["TF-IDF Vectorization\n(Max 10,000 N-Gram Features)"]
        F2 --> H["Feature Stacking\n(scipy.sparse.hstack)\n[59,196 x 10,010]"]
        G1 --> H
    end

    subgraph Modeling ["Model Training & Benchmarking"]
        H --> M1["Logistic Regression\n(max_iter=1000)"]
        H --> M2["Linear SVC\n(Linear Support Vector Classifier)"]
    end

    subgraph Evaluation ["Evaluation & Export"]
        M1 --> EV["Accuracy & Classification Report"]
        M2 --> EV
        M1 --> EXP["Pipeline Serialization\n(twitter_sentiment_pipeline.pkl)"]
    end
```

---

## 📊 Dataset Overview

The dataset consists of labeled tweets associated with diverse entities (brands, games, tech platforms).

| File | Records | Attributes | Description |
| :--- | :--- | :--- | :--- |
| `twitter_training.csv` | 74,682 (73,996 clean) | 4 columns | Primary training and evaluation corpus |
| `twitter_validation.csv`| 1,000 | 4 columns | Independent holdout validation corpus |

### Column Schema

1. **`Twitter_ID`** (`int`): Unique identifier for the tweet.
2. **`Entity`** (`str`): Target company, game, or product (e.g., *Borderlands*, *Microsoft*, *Call of Duty*, *Verizon*, *FIFA*).
3. **`Sentiment`** (`str`): Multi-class ground truth target label:
   - `Positive`: Favorable commentary, praise, or excitement.
   - `Negative`: Complaints, frustration, bugs, or critique.
   - `Neutral`: Factual statements, news shares, neutral inquiries.
   - `Irrelevant`: Unrelated chatter, spam, or off-topic mentions.
4. **`Tweet_Content`** (`str`): Raw tweet text string.

### Missing Value Treatment

The training dataset initially contained **686 null values** in the `Tweet_Content` column. These entries were dropped, resulting in **73,996 clean observations**.

---

## 🧹 Data Preprocessing & NLP Pipeline

The textual pipeline consists of two stages designed for speed and quality:

1. **Regex Cleaning**:
   - Conversion to uniform lowercase.
   - Stripping URLs (`http\S+|www\S+`).
   - Removing Twitter user mentions (`@\w+`).
   - Filtering punctuation, special characters, emojis, and digits (`[^a-zA-Z\s]`).

2. **spaCy Token Normalization**:
   - Processed with `en_core_web_sm` with `parser` and `ner` modules disabled.
   - Batch-processed with `nlp.pipe(pre_cleaned, batch_size=1000)` for optimal performance.
   - Removal of stop words (`token.is_stop`) and short noise tokens (`len <= 1`).

---

## ⚙️ Feature Engineering & Representation

To maximize classification accuracy, the pipeline constructs a hybrid representation combining textual semantics and entity identity:

### 1. Entity Discretization & Encoding
- The top 9 most frequent entities in the training set are identified to avoid sparsity:
  - `0`: Microsoft
  - `1`: LeagueOfLegends
  - `2`: CallOfDutyBlackopsColdWar
  - `3`: CallOfDuty
  - `4`: Verizon
  - `5`: Dota2
  - `6`: NBA2K
  - `7`: FIFA
  - `8`: TomClancysRainbowSix
  - `9`: *Other* (all remaining brands / unseen test entities)
- The mapped integer labels are transformed using `OneHotEncoder(handle_unknown='ignore')` yielding a **10-dimensional sparse feature matrix**.

### 2. TF-IDF Text Representation
- Cleaned tweet texts are vectorized using `TfidfVectorizer(max_features=10000)`.
- Fitted strictly on `X_train` to prevent data leakage, then transformed on `X_test`.

### 3. Sparse Fusion
- Text TF-IDF features and entity One-Hot encodings are concatenated horizontally via `scipy.sparse.hstack`:
  $$\text{Final Feature Matrix Shape} = (N, 10010)$$
  - Training matrix: `(59,196, 10,010)`
  - Testing matrix: `(14,800, 10,010)`

---

## 📈 Model Training & Evaluation

Data is partitioned using an $80/20$ stratified split based on target sentiments (`stratify=y`, `random_state=42`).

### Performance Comparison

| Model | Overall Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Weighted F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **74.20%** | 0.75 | 0.73 | 0.73 | 0.74 |
| **Linear SVC** | **78.62%** | **0.79** | **0.77** | **0.78** | **0.79** |

*Note: Linear SVC outperforms Logistic Regression across all metrics by ~4.4% overall accuracy and demonstrates superior precision and recall across all four classes.*

---

### Detailed Classification Reports

#### 1. Logistic Regression (`max_iter=1000`)
```text
=== Logistic Regression ===
Accuracy: 0.74196 (74.20%)

              precision    recall  f1-score   support

  Irrelevant       0.76      0.60      0.67      2575
    Negative       0.76      0.82      0.79      4472
     Neutral       0.76      0.69      0.72      3622
    Positive       0.70      0.79      0.75      4131

    accuracy                           0.74     14800
   macro avg       0.75      0.73      0.73     14800
weighted avg       0.74      0.74      0.74     14800
```

#### 2. Linear Support Vector Classifier (`LinearSVC`)
```text
=== Linear SVC ===
Accuracy: 0.78622 (78.62%)

              precision    recall  f1-score   support

  Irrelevant       0.81      0.69      0.75      2575
    Negative       0.81      0.84      0.82      4472
     Neutral       0.81      0.74      0.78      3622
    Positive       0.74      0.82      0.78      4131

    accuracy                           0.79     14800
   macro avg       0.79      0.77      0.78     14800
weighted avg       0.79      0.79      0.79     14800
```

---

## 📁 Project Directory Structure

```text
Twitter Sentiment Analysis/
│
├── Dataset/
│   ├── twitter_training.csv          # Training dataset (~74k rows)
│   └── twitter_validation.csv        # Holdout validation dataset (~1k rows)
│
├── Twitter_Sentiment_Analysis.ipynb  # End-to-end Jupyter Notebook (EDA, Modeling, Eval)
├── twitter_sentiment_pipeline.pkl    # Serialized model & transformation bundle
└── README.md                         # Comprehensive documentation
```

---

## 💻 Installation & Setup

### Prerequisites
- Python 3.8+
- Recommended: A virtual environment (`venv` or `conda`)

### 1. Clone or Navigate to the Repository
```bash
cd "c:\Users\Raiyan\Downloads\Twitter Sentiment Analysis"
```

### 2. Create and Activate a Virtual Environment
```bash
# On Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# On Linux/macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Required Dependencies
```bash
pip install pandas numpy scikit-learn scipy spacy seaborn matplotlib joblib jupyter
```

### 4. Download spaCy English Core Model
```bash
python -m spacy download en_core_web_sm
```

---

## 📖 Usage Guide

### 1. Running the Jupyter Notebook
Launch Jupyter Notebook or Jupyter Lab:
```bash
jupyter notebook Twitter_Sentiment_Analysis.ipynb
```
Follow the sequentially documented cells from Data Loading, EDA, Preprocessing, Modeling, through to Pipeline Export.

---

### 2. Using the Pre-Trained Pipeline for Inference

The trained pipeline bundle `twitter_sentiment_pipeline.pkl` encapsulates the model and all associated transformations. You can directly perform inference on new tweets using the script below:

```python
import re
import joblib
import spacy
import pandas as pd
from scipy.sparse import hstack

# 1. Load spaCy
nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

# 2. Load the pipeline bundle
bundle = joblib.load("twitter_sentiment_pipeline.pkl")
model = bundle["model"]
tfidf_vectorizer = bundle["tfidf_vectorizer"]
ohe_entity = bundle["ohe_entity"]
entity_map = bundle["entity_map"]
le_sentiment = bundle["le_sentiment"]

# 3. Define new incoming data
new_data = pd.DataFrame({
    "Entity": ["Borderlands", "Microsoft", "UnknownBrand"],
    "Tweet_Content": [
        "This new update is amazing and super fun to play!",
        "The servers keep crashing every single hour, terrible service.",
        "I just bought groceries at the store today."
    ]
})

# 4. Clean text using the identical pipeline
cleaned_tweets = []
for text in new_data["Tweet_Content"]:
    text = re.sub(r"http\S+|www\S+|@\w+|[^a-zA-Z\s]", " ", str(text).lower())
    doc = nlp(text)
    words = [token.text for token in doc if not token.is_stop and len(token.text.strip()) > 1]
    cleaned_tweets.append(" ".join(words))

# 5. Transform features
mapped_entities = new_data["Entity"].map(entity_map).fillna(9).astype(int)
text_vec = tfidf_vectorizer.transform(cleaned_tweets)
ent_vec = ohe_entity.transform(mapped_entities.to_frame())
X_infer = hstack([text_vec, ent_vec])

# 6. Predict and decode labels
predictions = model.predict(X_infer)
sentiments = le_sentiment.inverse_transform(predictions)

# 7. Output results
for entity, tweet, sentiment in zip(new_data["Entity"], new_data["Tweet_Content"], sentiments):
    print(f"[{entity}] -> '{tweet}'")
    print(f"Predicted Sentiment: {sentiment}\n")
```

#### Sample Output:
```text
[Borderlands] -> 'This new update is amazing and super fun to play!'
Predicted Sentiment: Positive

[Microsoft] -> 'The servers keep crashing every single hour, terrible service.'
Predicted Sentiment: Negative

[UnknownBrand] -> 'I just bought groceries at the store today.'
Predicted Sentiment: Positive
```

---

## 🔍 Key Findings & Insights

1. **Entity Context Matters**: Incorporating the target entity alongside tweet content allows the classifier to distinguish between entity-specific jargon and generic sentiment.
2. **Support Vector Machines Excel on Sparse Text**: `LinearSVC` achieved a significant performance edge (**78.62%** vs. **74.20%**) over Logistic Regression due to its ability to find maximum-margin decision boundaries in high-dimensional text spaces ($10,010$ dimensions).
3. **Class Difficulties**: Both models showed highest recall on `Negative` and `Positive` classes, while `Irrelevant` sentiment demonstrated lower recall ($0.60$ – $0.69$), as irrelevant tweets often share generic vocabulary with neutral and positive posts.

---

## 🔮 Future Enhancements

- [ ] **Transformer Models**: Benchmark fine-tuned BERT/RoBERTa/DeBERTa architectures (e.g., `cardiffnlp/twitter-roberta-base-sentiment`).
- [ ] **Hyperparameter Tuning**: Run systematic GridSearchCV or Bayesian Optimization on regularization parameters ($C$, penalty).
- [ ] **FastAPI / Flask Microservice**: Expose the pipeline as a lightweight REST API for containerized sentiment scoring.
- [ ] **Interactive Streamlit Web Dashboard**: Build an intuitive UI allowing users to type custom tweets, select entities, and view confidence score distributions.
- [ ] **Handling Class Imbalance**: Experiment with class weighting (`class_weight='balanced'`) to boost recall for minority/irrelevant categories.

---

## 📜 License & Acknowledgments

- **Dataset**: Twitter Sentiment Analysis Dataset available on Kaggle / research repositories.
- **Tools**: Scikit-Learn, spaCy, Pandas, Seaborn, Matplotlib, Joblib.
- **License**: MIT License. Feel free to use, modify, and build upon this project for research and development.

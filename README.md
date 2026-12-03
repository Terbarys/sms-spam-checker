# SMS & Email Spam Detection (Pre-flight Checker)

## Project Overview
A machine learning web application for detecting spam messages. Helps businesses and marketers check SMS and email campaign drafts before sending to evaluate blocking risks and identify trigger words.

## Dataset
- **Source:** Kaggle — SMS Spam Collection Dataset (5,572 raw messages; 5,169 unique messages after cleaning).
- **Classes:** `ham` (legitimate messages — 87.4%) and `spam` (12.6%).

## Model Comparison (TF-IDF + Classifiers)
1. **Logistic Regression (Baseline)** — linear baseline classifier.
2. **Multinomial Naive Bayes** — selected production model (highest Precision, preventing false blocking of legitimate messages).
3. **Random Forest Classifier** — ensemble tree-based classifier.

## Local Setup & Run
1. Install dependencies: `pip install -r requirements.txt`
2. Run the web app: `streamlit run app.py`

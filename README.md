# SMS & Email Spam Detection

## Project Overview
Machine learning project. Бизнес, маркетинг салаларында хабарландыруларын спамға тексеретін модель.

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

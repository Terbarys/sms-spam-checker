import streamlit as st
import joblib

# 1. Page configuration
st.set_page_config(page_title="SMS and Email Spam Checker", layout="centered")

# 2. Load trained model and vectorizer
@st.cache_resource
def load_artifacts():
    model = joblib.load("spam_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer

model, vectorizer = load_artifacts()

# Initialize session state for text input
if "message_input" not in st.session_state:
    st.session_state.message_input = ""

def set_normal_example():
    st.session_state.message_input = "Hi! Your order #1234567 has been shipped and will arrive tomorrow at 14:00."

def set_spam_example():
    st.session_state.message_input = "URGENT! You have WON a FREE iPhone! Call 1234567890 now to claim your cash prize!"

# 3. Header and description
st.title("SMS & Email Spam Checker", anchor=False)
st.write(
    "Checking tool for businesses and marketers: paste your message text "
    "before launching a campaign to evaluate the risk of being blocked by spam filters"
)

# 4. Quick test buttons
st.subheader("Quick test examples:", anchor=False)
col1, col2 = st.columns(2)
col1.button("Normal Service SMS", on_click=set_normal_example)
col2.button("Promotional Spam SMS", on_click=set_spam_example)

# 5. Text input area
user_text = st.text_area(
    "Message text (please only in English):",
    key="message_input",
    height=130,
    placeholder="Enter SMS or Email text here..."
)

# 6. Prediction and trigger words analysis
if st.button("Check Message", type="primary"):
    if not user_text.strip():
        st.warning("Please enter a message text")
    else:
        vec = vectorizer.transform([user_text])
        prediction = model.predict(vec)[0]
        proba = model.predict_proba(vec)[0]
        spam_prob = proba[1] * 100

        st.divider()

        if prediction == 1:
            st.error(f"High Spam Risk! Spam probability: **{spam_prob:.1f}%**")
        else:
            st.success(f"Safe Message. Spam probability: **{spam_prob:.1f}%**")

        st.progress(int(spam_prob))

        feature_names = vectorizer.get_feature_names_out()
        nonzero_indices = vec.nonzero()[1]
        log_prob_diff = model.feature_log_prob_[1] - model.feature_log_prob_[0]

        trigger_words = [
            (feature_names[i], log_prob_diff[i])
            for i in nonzero_indices
            if log_prob_diff[i] > 0.5
        ]
        trigger_words.sort(key=lambda x: x[1], reverse=True)

        if trigger_words:
            st.subheader("Spam trigger words detected:")
            words_list = ", ".join([f"`{word}`" for word, _ in trigger_words])
            st.write(f"Filter flagged the following words: {words_list}")
            st.caption("Recommendation: replace these words with neutral alternatives to lower spam risk.")
        else:
            st.info("No obvious spam trigger words detected")

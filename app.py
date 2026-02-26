import streamlit as st
import pandas as pd
import nltk
import re

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

nltk.download('stopwords')

st.title("Twitter Sentiment Analysis AI ")
st.markdown("### Developed by Hariom Shrinath 🚀")

# -------- Clean Text --------
def clean_text(text):
    if isinstance(text, str):
        text = text.lower()
        text = re.sub(r"http\S+", "", text)
        text = re.sub(r"[^a-zA-Z\s]", "", text)
        return text
    return ""

# -------- Load & Train Model Only Once --------
@st.cache_resource
def load_model():
    train_df = pd.read_csv("twitter_training.csv")
    train_df.columns = ["id", "entity", "sentiment", "text"]

    train_df["text"] = train_df["text"].apply(clean_text)

    vectorizer = TfidfVectorizer(
        ngram_range=(1,2),
        max_features=10000,
        stop_words='english'
    )

    X_train = vectorizer.fit_transform(train_df["text"])
    y_train = train_df["sentiment"]

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    return model, vectorizer

model, vectorizer = load_model()

# -------- UI --------
user_input = st.text_area("Enter a tweet:")

if st.button("Predict"):
    if user_input.strip() != "":
        cleaned = clean_text(user_input)
        vectorized = vectorizer.transform([cleaned])
        prediction = model.predict(vectorized)[0]
        st.success(f"Predicted Sentiment: {prediction}")
    else:
        st.warning("Please enter some text.")
import plotly.express as px
import pandas as pd

import streamlit as st
import pickle
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# ==================================================
# Load Model & Tokenizer
# ==================================================

model = load_model("models/bilstm_model.keras")

with open("models/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)


# ==================================================
# Constants
# ==================================================

MAX_LEN = 100

labels = [
    "Toxic",
    "Severe Toxic",
    "Obscene",
    "Threat",
    "Insult",
    "Identity Hate"
]


# ==================================================
# Prediction Function
# ==================================================

def predict_comment(comment):

    seq = tokenizer.texts_to_sequences([comment])

    padded = pad_sequences(
        seq,
        maxlen=MAX_LEN,
        padding="post"
    )

    prediction = model.predict(padded, verbose=0)[0]

    return prediction


# ==================================================
# Streamlit UI
# ==================================================

st.set_page_config(
    page_title="Toxic Comment Classifier",
    page_icon="💬",
    layout="centered"
)

st.title("💬 Toxic Comment Classification")
st.markdown(
    "Detect whether a comment contains toxic content using a Bidirectional LSTM model."
)

comment = st.text_area(
    "Enter a comment:",
    height=150,
    placeholder="Type a comment here..."
)

if st.button("Predict"):

    if comment.strip() == "":
        st.warning("Please enter a comment.")
    else:

        preds = predict_comment(comment)

# ==========================================
# Risk Assessment
# ==========================================

        max_score = max(preds)

        if max_score < 0.30:
             risk = "🟢 LOW RISK"

        elif max_score < 0.70:
            risk = "🟡 MEDIUM RISK"

        else:
            risk = "🔴 HIGH RISK"

        st.subheader("Risk Assessment")
        st.info(f"Risk Level: {risk}")

# ==========================================
# Prediction Results
# ==========================================

        st.subheader("Detected Categories")

        toxic_found = False

        for label, score in zip(labels, preds):

            if score >= 0.5:

                toxic_found = True

            st.error(
            f"{label}: {score:.2%}"
            )

        if not toxic_found:
             st.success("✅ Comment appears Non-Toxic")

# ==========================================
# Probability Chart
# ==========================================

        st.subheader("Probability Scores")

        results_df = pd.DataFrame({
            "Category": labels,
            "Probability": preds * 100
            })

        fig = px.bar(
        results_df,
        x="Category",
        y="Probability",
        text="Probability",
        title="Toxicity Category Probabilities"
        )

        fig.update_traces(
         texttemplate="%{y:.1f}%",
        textposition="outside"
            )

        fig.update_layout(
         yaxis_title="Probability (%)",
        xaxis_title="Category"
        )

        st.plotly_chart(
            fig,
        use_container_width=True
            )
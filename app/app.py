"""
Shopee Reviews Classification — Streamlit app.

Select a product, then view its reviews split into "Relevant" and
"Irrelevant" buckets as predicted by the Word2Vec + CNN model.

Run with:
    streamlit run app/app.py
"""

import os
import sys

import numpy as np
import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json

# Allow running `streamlit run app/app.py` from the repo root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

MAX_SEQUENCE_LENGTH = 170
DEFAULT_SAMPLE_SIZE = 500

MODEL_PATH = os.environ.get("MODEL_PATH", "models/cnn_review_classifier.keras")
TOKENIZER_PATH = os.environ.get("TOKENIZER_PATH", "models/tokenizer.json")

# Map each selectable product to the dataset of reviews to classify.
# Only Ramen Samyang and Sambal Che Nor were labelled in this project.
PRODUCT_DATA = {
    "Ramen Samyang": "data/labelledRamen.xlsx",
    "Sambal Che Nor": "data/Combined.xlsx",
}


@st.cache_resource
def load_artifacts():
    model = load_model(MODEL_PATH)
    with open(TOKENIZER_PATH, "r") as f:
        tokenizer = tokenizer_from_json(f.read())
    return model, tokenizer


@st.cache_data
def load_reviews(path: str):
    df = pd.read_excel(path)
    if "Comment" not in df.columns:
        raise ValueError(f"Expected a 'Comment' column in {path}")
    return df["Comment"].dropna().astype(str).tolist()


@st.cache_data(show_spinner=False)
def classify_reviews(product: str, sample_size: int, _model, _tokenizer):
    """Classify a random sample of a product's reviews.

    Cached per (product, sample_size) so re-selecting an already-viewed
    combination is instant. `_model`/`_tokenizer` are prefixed with an
    underscore so Streamlit doesn't try to hash them for the cache key.
    """
    path = PRODUCT_DATA[product]
    reviews = load_reviews(path)

    if sample_size and sample_size < len(reviews):
        rng = np.random.default_rng(seed=42)
        reviews = list(rng.choice(reviews, size=sample_size, replace=False))

    sequences = _tokenizer.texts_to_sequences(reviews)
    padded = pad_sequences(sequences, maxlen=MAX_SEQUENCE_LENGTH)

    predictions = _model.predict(padded, verbose=0)
    predicted_classes = (predictions > 0.5).astype("int32").flatten()

    relevant = [r for r, p in zip(reviews, predicted_classes) if p == 0]
    irrelevant = [r for r, p in zip(reviews, predicted_classes) if p == 1]
    return relevant, irrelevant


def main():
    st.set_page_config(page_title="E-Commerce Review Classifier", layout="wide")

    st.markdown(
        """
        <style>
        .stButton > button {
            background-color: #4C6EF5;
            color: white;
            border-radius: 10px;
        }
        .stButton > button:hover {
            background-color: #5C7CFA;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("🛒 E-Commerce Review Classification")
    st.caption("Word2Vec + CNN model for detecting irrelevant Shopee reviews")

    st.sidebar.header("🔧 Options")
    selected_product = st.sidebar.selectbox("Select Product", list(PRODUCT_DATA.keys()))
    sample_size = st.sidebar.slider(
        "Reviews to classify", min_value=100, max_value=2000, value=DEFAULT_SAMPLE_SIZE, step=100,
        help="Classifying the full dataset (10k+ reviews) on CPU can take a while. "
             "This samples a subset for a fast demo — increase it if you want a larger sample.",
    )
    classify_button = st.sidebar.button("Submit")

    st.sidebar.markdown(
        """
        Tired of reviews that don't help you decide? This tool uses a
        Word2Vec + CNN model to separate relevant reviews from irrelevant
        ones (delivery/packaging comments, off-topic text, etc).

        **How to use:**
        1. Select a product.
        2. (Optional) adjust the sample size.
        3. Click Submit.
        4. Browse the Relevant / Irrelevant columns.

        *Note: running on CPU, so a smaller sample = faster results.*
        """
    )

    if not os.path.exists(MODEL_PATH):
        st.error(f"Model not found at `{MODEL_PATH}`. Train a model first with `src/train.py`.")
        return

    if classify_button:
        model, tokenizer = load_artifacts()
        with st.spinner(f"Classifying {sample_size} reviews for {selected_product}... this may take a moment on CPU."):
            relevant_reviews, irrelevant_reviews = classify_reviews(selected_product, sample_size, model, tokenizer)

        col1, col2 = st.columns(2)

        with col1:
            st.header(f"📝 Relevant Reviews ({len(relevant_reviews)})")
            with st.expander("Show/Hide", expanded=True):
                for review in relevant_reviews:
                    st.success(review)

        with col2:
            st.header(f"❌ Irrelevant Reviews ({len(irrelevant_reviews)})")
            with st.expander("Show/Hide", expanded=True):
                for review in irrelevant_reviews:
                    st.warning(review)

    st.markdown("---")
    st.caption("Final Year Project by Megat Muizzuddin Bin Zainol · UiTM")


if __name__ == "__main__":
    main()

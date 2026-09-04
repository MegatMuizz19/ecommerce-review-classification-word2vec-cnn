"""
Classify reviews as relevant (0) or irrelevant (1) using the trained model.

Usage:
    # Classify a single review from the command line
    python src/predict.py --text "Fast delivery, thank you seller"

    # Classify all reviews in an Excel file (a 'Comment' column is expected)
    python src/predict.py --input data/labelledRamen.xlsx --output predictions.csv
"""

import argparse
import json

import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json

MAX_SEQUENCE_LENGTH = 170


def load_artifacts(model_path: str, tokenizer_path: str):
    model = load_model(model_path)
    with open(tokenizer_path, "r") as f:
        tokenizer = tokenizer_from_json(f.read())
    return model, tokenizer


def classify(texts, model, tokenizer):
    sequences = tokenizer.texts_to_sequences(texts)
    padded = pad_sequences(sequences, maxlen=MAX_SEQUENCE_LENGTH)
    probs = model.predict(padded).flatten()
    preds = (probs > 0.5).astype(int)  # 0 = relevant, 1 = irrelevant
    return preds, probs


def main():
    parser = argparse.ArgumentParser(description="Classify reviews as relevant/irrelevant.")
    parser.add_argument("--model-path", default="models/cnn_review_classifier.keras")
    parser.add_argument("--tokenizer-path", default="models/tokenizer.json")
    parser.add_argument("--text", help="A single review to classify")
    parser.add_argument("--input", help="Excel/CSV file with a 'Comment' column to classify in bulk")
    parser.add_argument("--output", default="predictions.csv", help="Output path for bulk predictions")
    args = parser.parse_args()

    if not args.text and not args.input:
        parser.error("Provide either --text for a single review or --input for a file.")

    model, tokenizer = load_artifacts(args.model_path, args.tokenizer_path)

    if args.text:
        preds, probs = classify([args.text], model, tokenizer)
        label = "Irrelevant" if preds[0] == 1 else "Relevant"
        print(f"Review: {args.text}")
        print(f"Prediction: {label} (confidence: {probs[0]:.4f})")
        return

    if args.input.endswith((".xlsx", ".xls")):
        df = pd.read_excel(args.input)
    else:
        df = pd.read_csv(args.input)

    if "Comment" not in df.columns:
        raise ValueError("Input file must contain a 'Comment' column.")

    preds, probs = classify(df["Comment"].astype(str).tolist(), model, tokenizer)
    df["predicted_label"] = preds
    df["predicted_class"] = np.where(preds == 1, "Irrelevant", "Relevant")
    df["confidence"] = probs

    df.to_csv(args.output, index=False)
    print(f"Saved {len(df)} predictions to {args.output}")
    print(df["predicted_class"].value_counts())


if __name__ == "__main__":
    main()

"""
Train the Word2Vec + CNN irrelevant-review classifier.

Reproduces the pipeline described in the FYP report:
  1. Load labelled data (Comment, Label columns)
  2. Train a skip-gram Word2Vec model on the corpus
  3. Tokenize + pad review text
  4. Build an embedding matrix from Word2Vec vectors
  5. Train a CNN with parallel bigram/trigram/fourgram Conv1D branches
  6. Evaluate with K-fold cross-validation
  7. Save the best model + tokenizer

Usage:
    python src/train.py --data data/Combined.xlsx --epochs 10 --folds 10
"""

import argparse
import json
import multiprocessing
import os

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from gensim.models.doc2vec import TaggedDocument
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn import utils
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.layers import Conv1D, Dense, Dropout, Embedding, GlobalMaxPooling1D, Input, concatenate
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

from preprocess import ensure_nltk_data, clean_comment

MAX_SEQUENCE_LENGTH = 170
NUM_WORDS = 1000
EMBEDDING_DIM = 200


def labelize_reviews(reviews, label_prefix):
    return [TaggedDocument(str(t).split(), [f"{label_prefix}_{i}"]) for i, t in zip(reviews.index, reviews)]


def build_cnn(vocab_size=10000, embedding_dim=EMBEDDING_DIM, max_len=MAX_SEQUENCE_LENGTH,
              embedding_matrix=None, dropout=0.4, learning_rate=0.0001):
    review_input = Input(shape=(max_len,), dtype="int32")

    if embedding_matrix is not None:
        embedding = Embedding(vocab_size, embedding_dim, weights=[embedding_matrix], trainable=True)(review_input)
    else:
        embedding = Embedding(vocab_size, embedding_dim)(review_input)

    bigram = Conv1D(filters=100, kernel_size=2, padding="valid", activation="relu", strides=1)(embedding)
    bigram = GlobalMaxPooling1D()(bigram)

    trigram = Conv1D(filters=100, kernel_size=3, padding="valid", activation="relu", strides=1)(embedding)
    trigram = GlobalMaxPooling1D()(trigram)

    fourgram = Conv1D(filters=100, kernel_size=4, padding="valid", activation="relu", strides=1)(embedding)
    fourgram = GlobalMaxPooling1D()(fourgram)

    merged = concatenate([bigram, trigram, fourgram], axis=1)
    merged = Dense(256, activation="relu")(merged)
    merged = Dropout(dropout)(merged)
    output = Dense(1, activation="sigmoid")(merged)

    model = Model(inputs=[review_input], outputs=[output])
    model.compile(loss="binary_crossentropy", optimizer=Adam(learning_rate=learning_rate), metrics=["accuracy"])
    return model


def main():
    parser = argparse.ArgumentParser(description="Train the Word2Vec + CNN review classifier.")
    parser.add_argument("--data", default="data/Combined.xlsx", help="Path to labelled Excel dataset (Comment, Label columns)")
    parser.add_argument("--models-dir", default="models", help="Directory to save model + tokenizer")
    parser.add_argument("--epochs", type=int, default=10, help="Epochs per fold")
    parser.add_argument("--folds", type=int, default=10, help="Number of K-fold splits")
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--w2v-epochs", type=int, default=30, help="Word2Vec training epochs")
    parser.add_argument("--skip-clean", action="store_true", help="Skip stopword/special-char cleaning (data already clean)")
    args = parser.parse_args()

    os.makedirs(args.models_dir, exist_ok=True)

    print(f"Loading data from {args.data} ...")
    df = pd.read_excel(args.data)
    df = df.dropna().reset_index(drop=True)

    if not args.skip_clean:
        ensure_nltk_data()
        print("Cleaning text (lowercase, strip special chars, remove stopwords) ...")
        df["Comment"] = df["Comment"].apply(clean_comment)

    x = df["Comment"]
    y = df["Label"]

    X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    print(f"Train: {len(X_train)}  Test: {len(X_test)}")

    # --- Word2Vec ---
    print("Training Word2Vec embeddings ...")
    all_x = pd.concat([X_train, X_test])
    all_x_w2v = labelize_reviews(all_x, "all")

    cores = multiprocessing.cpu_count()
    w2v_model = Word2Vec(sg=1, vector_size=EMBEDDING_DIM, negative=5, window=2, min_count=2,
                          workers=cores, alpha=0.065, min_alpha=0.065)
    w2v_model.build_vocab([x.words for x in all_x_w2v])

    for _ in range(args.w2v_epochs):
        w2v_model.train(utils.shuffle([x.words for x in all_x_w2v]), total_examples=len(all_x_w2v), epochs=1)
        w2v_model.alpha -= 0.002
        w2v_model.min_alpha = w2v_model.alpha

    w2v_path = os.path.join(args.models_dir, "w2v_model.word2vec")
    w2v_model.save(w2v_path)
    print(f"Saved Word2Vec model to {w2v_path}")

    embeddings_index = {w: w2v_model.wv[w] for w in w2v_model.wv.key_to_index}
    print(f"Found {len(embeddings_index)} word vectors.")

    # --- Tokenization ---
    tokenizer = Tokenizer(num_words=NUM_WORDS)
    tokenizer.fit_on_texts(X_train)

    tokenizer_path = os.path.join(args.models_dir, "tokenizer.json")
    with open(tokenizer_path, "w") as f:
        f.write(tokenizer.to_json())
    print(f"Saved tokenizer to {tokenizer_path}")

    X_train_seq = pad_sequences(tokenizer.texts_to_sequences(X_train), maxlen=MAX_SEQUENCE_LENGTH)
    X_test_seq = pad_sequences(tokenizer.texts_to_sequences(X_test), maxlen=MAX_SEQUENCE_LENGTH)

    embedding_matrix = np.zeros((NUM_WORDS, EMBEDDING_DIM))
    for word, i in tokenizer.word_index.items():
        if i >= NUM_WORDS:
            continue
        vec = embeddings_index.get(word)
        if vec is not None:
            embedding_matrix[i] = vec

    # --- K-fold CNN training ---
    x_all = np.concatenate((X_train_seq, X_test_seq), axis=0)
    y_all = np.concatenate((y_train, y_test), axis=0)

    kf = KFold(n_splits=args.folds, shuffle=True, random_state=100)

    best_model_path = os.path.join(args.models_dir, "cnn_review_classifier.keras")
    best_acc = -1
    fold_no = 1

    for train_idx, test_idx in kf.split(x_all, y_all):
        print(f"\n--- Fold {fold_no}/{args.folds} ---")
        x_tr, x_te = x_all[train_idx], x_all[test_idx]
        y_tr, y_te = y_all[train_idx], y_all[test_idx]

        model = build_cnn(vocab_size=NUM_WORDS, embedding_matrix=embedding_matrix,
                           dropout=args.dropout, learning_rate=args.learning_rate)

        checkpoint_path = os.path.join(args.models_dir, f"fold{fold_no}_best.keras")
        checkpoint = ModelCheckpoint(checkpoint_path, monitor="val_accuracy", verbose=0,
                                      save_best_only=True, mode="max")

        model.fit(x_tr, y_tr, validation_data=(x_te, y_te), epochs=args.epochs,
                  batch_size=32, callbacks=[checkpoint], verbose=1)

        y_pred = (model.predict(x_te) > 0.5).astype("int32")
        acc = accuracy_score(y_te, y_pred)
        prec = precision_score(y_te, y_pred)
        rec = recall_score(y_te, y_pred)
        f1 = f1_score(y_te, y_pred)
        print(f"Fold {fold_no}: accuracy={acc:.4f} precision={prec:.4f} recall={rec:.4f} f1={f1:.4f}")

        if acc > best_acc:
            best_acc = acc
            model.save(best_model_path)
            print(f"New best model (accuracy={acc:.4f}) saved to {best_model_path}")

        fold_no += 1

    print(f"\nTraining complete. Best accuracy: {best_acc:.4f}")
    print(f"Best model: {best_model_path}")
    print(f"Tokenizer: {tokenizer_path}")


if __name__ == "__main__":
    main()

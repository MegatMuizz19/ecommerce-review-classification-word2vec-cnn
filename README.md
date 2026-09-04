# 🛒ecommerce-review-classification-word2vec-cnn

A deep learning system that detects **irrelevant e-commerce reviews** (e.g. "fast delivery, thanks seller!" left on a food product with no mention of taste or quality) using a combination of **Word2Vec** word embeddings and a **CNN** classifier.

Originally built as my Final Year Project (FYP) for the Bachelor of Information Systems (Hons.) Intelligent Systems Engineering at Universiti Teknologi MARA

📄 [Read the full thesis (PDF)](docs/thesis.pdf) — full methodology, literature review, and results

> **Disclaimer:** This is an independent academic/research project. It is not affiliated with, endorsed by, or sponsored by Shopee. Product/company names are used only to describe the data source and research context.

## Results

| Metric | Score |
|---|---|
| **CNN accuracy** (best, 10-fold CV) | **99.78%** |
| Precision | 100% |
| Recall | 99.69% |
| F1-score | 99.84% |
| Word2Vec embedding accuracy | 87.19% |
| Dataset size | 68,878 scraped reviews, 11,828 manually labelled |

Best result achieved with: 10-fold cross-validation, learning rate `0.0001`, dropout `0.4`, Adam optimizer, batch size 32.

## Demo

The Streamlit app lets you pick a product and see its reviews split into **Relevant** and **Irrelevant** buckets:

```bash
streamlit run app/app.py
```

## How it works

```
Shopee reviews (scraped via API)
        ↓
Data cleaning (dedup, special chars, Malay→English translation)
        ↓
Manual labelling (Doccano) — Relevant (0) / Irrelevant (1)
        ↓
Word2Vec (skip-gram, 200-dim embeddings)
        ↓
CNN — parallel bigram / trigram / fourgram Conv1D branches
        → concatenated → Dense(256, relu) → Dropout → Dense(1, sigmoid)
        ↓
Trained with 5-fold / 10-fold cross-validation
        ↓
Best model deployed in a Streamlit app
```

A review is labelled **irrelevant** if it focuses on delivery speed, packaging, or seller service rather than the product itself (e.g. "fast delivery, thank you seller" on a ramen review with no mention of taste).

## Project structure

```
.
├── app/
│   └── app.py              # Streamlit demo app
├── src/
│   ├── scrape.py            # Shopee review scraper (CLI)
│   ├── preprocess.py        # Shared text cleaning utilities
│   ├── train.py              # Word2Vec + CNN training pipeline (CLI)
│   └── predict.py            # Inference on new text / files (CLI)
├── notebooks/
│   └── (original exploratory notebooks, for reference)
├── data/
│   ├── Combined.xlsx         # 11,828 labelled reviews (Comment, Label)
│   └── labelledRamen.xlsx    # Labelled Ramen Samyang reviews
├── models/
│   ├── cnn_review_classifier.keras   # Trained model (99.78% accuracy)
│   └── tokenizer.json                # Fitted Keras tokenizer
├── requirements.txt
└── README.md
```

## Quickstart

> For a much more detailed, step-by-step walkthrough (including for Anaconda on Windows, with explanations for *why* each step exists and a troubleshooting table), see [docs/LAUNCH.md](docs/LAUNCH.md).

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the demo app

The trained model and tokenizer are already included in `models/`, so you can run the app immediately:

```bash
streamlit run app/app.py
```
<img width="1907" height="920" alt="image" src="https://github.com/user-attachments/assets/ba719de8-2ba6-44f8-87ab-42044d4a930a" />

### 3. Classify a review from the command line

```bash
python src/predict.py --text "Fast delivery, thank you seller"
# → Prediction: Irrelevant (confidence: 0.98)

python src/predict.py --text "The ramen was spicy and flavorful, will buy again"
# → Prediction: Relevant (confidence: 0.03)
```

Classify a whole file of reviews:
```bash
python src/predict.py --input data/labelledRamen.xlsx --output predictions.csv
```

### 4. Retrain the model yourself

```bash
python src/train.py --data data/Combined.xlsx --epochs 10 --folds 10
```
This reproduces the full Word2Vec + CNN pipeline and saves the best checkpoint to `models/cnn_review_classifier.keras`.

### 5. Scrape fresh review data (optional)

The included scraper hits Shopee's internal ratings API. It needs a Shopee session cookie, read from an environment variable so nothing sensitive is ever committed:

```bash
export SHOPEE_COOKIE="your_cookie_string_here"
python src/scrape.py --shop-id 2290586 --item-id 3231834640 --output data/raw_reviews.csv
```

> **Note:** this uses Shopee's API that were publicly showned in Shopee Open Platform website at that particular of time. It's provided as a reference implementation of the data-collection methodology described in the report — use responsibly and be mindful of Shopee's Terms of Service. Session cookies expire quickly, so you'll need to grab a fresh one from your own browser session (DevTools → Network tab → any request → Cookie header).

## Model details

- **Word embeddings:** skip-gram Word2Vec, 200 dimensions, window size 2, trained for 30 epochs on the full review corpus.
- **CNN architecture:** an embedding layer feeds three parallel `Conv1D` branches (kernel sizes 2/3/4, capturing bigram/trigram/fourgram patterns), each followed by global max pooling. The pooled outputs are concatenated, passed through a 256-unit dense layer with ReLU, then dropout, then a sigmoid output for binary classification.
- **Training:** 80/20 train-test split, then 5-fold and 10-fold cross-validation on the training set. Best result: 10-fold CV, 5–10 epochs, learning rate `0.0001`, dropout `0.4`.
- **Evaluation:** the final model was also tested against 22 hand-picked unseen reviews, all of which were classified correctly.

## Limitations

- Only ~17% of the 68,878 scraped reviews were manually labelled (11,828), due to the time cost of manual annotation — the report discusses active learning as a way to make this more efficient in future.
- Only 2 products (Ramen Samyang, Sambal Che Nor) have full labelled review sets included here, which is why the app's dropdown is limited to those two.
- No comparison against alternative architectures (e.g. BERT, LSTM) was performed — a natural next step noted in the report's future work section.
- The model was trained on a narrow scope — Malaysian Shopee reviews for a handful of food products. I'd expect it to overfit to the vocabulary and review patterns of that scope, and to generalize poorly to real-world data outside it — different product categories (e.g. electronics, fashion), different platforms, or different languages/regions would likely need retraining or fine-tuning on in-domain data before this model could be trusted on them.

## Reflections

This was built in 2024, before AI coding assistants were part of my (or most people's) workflow — the whole pipeline came out of documentation, YouTube tutorials, and a lot of Stack Overflow. Looking back, a few things I'd approach differently today:

- **Model choice**: Word2Vec + CNN was a solid, explainable choice at the time, but I'd now reach for fine-tuning a small pretrained transformer (e.g. DistilBERT) first — better semantic understanding with less manual embedding work. I flagged this as future work in the original thesis, and it still holds.
- **Labelling**: manually labelling 11,828 of 68,878 reviews was the single biggest time sink in the project. Active learning, or using an LLM to pre-label and having a human verify, would cut this down dramatically.
- **Engineering practices**: the original notebooks (kept in `notebooks/` for transparency) have hardcoded paths, duplicate cells, and other signs of exploratory, not production, code. This repo is the cleaned-up version.

I moved from this ML/NLP direction into **Data Engineering** after graduating — the project itself was the reason why. Building the full scrape → clean → label → train pipeline made me realize the part I found most interesting wasn't the model architecture, it was getting messy real-world data into a shape a model could actually use. That's ultimately what pulled me toward data engineering rather than continuing deeper into ML research.

## Tech stack

Python · TensorFlow/Keras · Gensim (Word2Vec) · scikit-learn · Streamlit · Pandas · NLTK

## Author

**Megat Muizzuddin Bin Zainol**
[LinkedIn](https://www.linkedin.com/in/megat-muizzuddin-9bb178301/)

## License

MIT — see [LICENSE](LICENSE).

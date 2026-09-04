# Notebooks (exploratory / historical reference)

These are the original exploratory notebooks from the FYP research process, included for transparency and to show the iterative development. They are **not** the recommended way to run this project — use the scripts in `src/` and `app/` instead, which are cleaned, parameterized, and reproducible.

- `01_modelling_exploratory.ipynb` — original Word2Vec + CNN experimentation. Contains hardcoded local paths, duplicate/dead cells, and multiple Gradio/Streamlit prototype attempts from different points in development.
- `02_shopee_webscrape_exploratory.ipynb` — original scraper notebook. Cell outputs have been stripped before publishing, since they contained real Shopee reviewer data (usernames, user IDs, profile info) captured during scraping.

If you want to reproduce the pipeline cleanly, see the [main README](../README.md) and use `src/train.py`, `src/predict.py`, and `src/scrape.py`.

"""
Shopee review scraper.

Pulls reviews for a given shop/item from Shopee's public ratings API and saves
them to CSV. Reads the session cookie from the SHOPEE_COOKIE environment
variable instead of hardcoding it, so nothing sensitive ever lands in git.

NOTE: this hits Shopee's internal (undocumented) API. It is provided here as
a reference implementation for reproducing the dataset collection process
described in the project's FYP report. Shopee's cookies are short-lived, so
you will need to supply a fresh one from your own browser session. Treat this
script as "bring your own cookie" — use responsibly and at your own risk with
respect to Shopee's Terms of Service.

Usage:
    export SHOPEE_COOKIE="your_cookie_string_here"
    python src/scrape.py --shop-id 2290586 --item-id 3231834640 --output data/raw_reviews.csv
"""

import argparse
import os
import sys
import time

import pandas as pd
import requests

SHOPEE_RATINGS_URL = "https://shopee.com.my/api/v2/item/get_ratings"


def scrape_reviews(shop_id: str, item_id: str, cookie: str, max_pages: int = 3110,
                    limit: int = 1, delay: float = 0.0) -> pd.DataFrame:
    """Page through Shopee's ratings API and collect reviews for one item."""
    session = requests.Session()
    session.headers.update({"Cookie": cookie})

    reviews = []
    offset = 0

    for _ in range(max_pages):
        params = {
            "itemid": item_id,
            "shopid": shop_id,
            "offset": offset,
            "limit": limit,
            "filter": "0",
            "flag": "0",
            "sort": "0",
            "append": "0",
            "before_bundle": "",
            "language": "en",
        }

        response = session.get(SHOPEE_RATINGS_URL, params=params).json()

        if response.get("error"):
            print(f"API error: {response['error']}", file=sys.stderr)
            break

        ratings = response.get("data", {}).get("ratings")
        if not ratings:
            break

        for rating in ratings:
            product_items = rating.get("product_items") or [{}]
            rating["model_name"] = product_items[0].get("model_name")
            reviews.append(rating)

        offset += len(ratings)
        print(f"Collected {len(reviews)} reviews so far (offset={offset})")

        if delay:
            time.sleep(delay)

    return pd.DataFrame(reviews)


def main():
    parser = argparse.ArgumentParser(description="Scrape Shopee product reviews.")
    parser.add_argument("--shop-id", required=True, help="Shopee shop ID")
    parser.add_argument("--item-id", required=True, help="Shopee item ID")
    parser.add_argument("--output", default="data/raw_reviews.csv", help="Output CSV path")
    parser.add_argument("--max-pages", type=int, default=3110, help="Max number of API pages to fetch")
    parser.add_argument("--delay", type=float, default=0.5, help="Delay in seconds between requests")
    args = parser.parse_args()

    cookie = os.environ.get("SHOPEE_COOKIE")
    if not cookie:
        print(
            "ERROR: SHOPEE_COOKIE environment variable is not set.\n"
            "Set it with a valid Shopee session cookie before running this script:\n"
            '  export SHOPEE_COOKIE="your_cookie_string_here"',
            file=sys.stderr,
        )
        sys.exit(1)

    df = scrape_reviews(args.shop_id, args.item_id, cookie, max_pages=args.max_pages, delay=args.delay)

    if df.empty:
        print("No reviews were collected.", file=sys.stderr)
        sys.exit(1)

    # Extract Taste / Quality sub-ratings from the comment text, if present
    if "comment" in df.columns:
        df[["Taste", "Quality"]] = df["comment"].str.extract(r"Taste:(.*?)\nQuality:(.*?)\n", expand=True)

    keep_cols = [c for c in [
        "orderid", "itemid", "cmtid", "ctime", "rating", "userid", "shopid",
        "comment", "rating_star", "Taste", "Quality", "model_name",
    ] if c in df.columns]
    df = df[keep_cols]

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Saved {len(df)} reviews to {args.output}")


if __name__ == "__main__":
    main()

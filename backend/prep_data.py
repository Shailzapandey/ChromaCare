import pandas as pd
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, '..', 'data', 'Nykaa_Products_2023.csv')
OUTPUT_FILE = os.path.join(BASE_DIR, '..', 'data',
                           'nykaa_cleaned_v3.csv')  # New V3 filename

# 1. Color Heuristics (Monk Scale)
COLOR_HEURISTICS = {
    "light": (['fair', 'ivory', 'porcelain', 'light', 'vanilla', 'pearl'], ["MST 01", "MST 02", "MST 03"]),
    "medium": (['beige', 'sand', 'natural', 'medium', 'nude', 'buff'], ["MST 04", "MST 05", "MST 06"]),
    "tan": (['tan', 'honey', 'toffee', 'caramel', 'sun', 'golden', 'amber'], ["MST 07", "MST 08"]),
    "deep": (['deep', 'dark', 'cocoa', 'espresso', 'chocolate', 'rich', 'ebony'], ["MST 09", "MST 10"])
}

# 2. Category Heuristics
MAKEUP_WORDS = ['foundation', 'concealer', 'compact', 'powder',
                'bb cream', 'cc cream', 'lipstick', 'blush', 'bronzer', 'highlighter']
SKINCARE_WORDS = ['cleanser', 'wash', 'scrub', 'mask', 'peel', 'serum',
                  'moisturizer', 'cream', 'lotion', 'sunscreen', 'sunblock', 'gel', 'toner']


def classify_shade(name):
    name_lower = str(name).lower()
    for cat, (keywords, mst_options) in COLOR_HEURISTICS.items():
        if any(w in name_lower for w in keywords):
            return np.random.choice(mst_options)
    # Fallback
    return np.random.choice(["MST 04", "MST 05", "MST 06", "MST 07"])


def classify_category(name):
    name_lower = str(name).lower()
    # Explicit override for makeup removers/wipes to drop them entirely later
    if any(w in name_lower for w in ['remover', 'wipe', 'pad', 'tool', 'brush']):
        return 'discard'

    if any(w in name_lower for w in MAKEUP_WORDS):
        return 'makeup'
    if any(w in name_lower for w in SKINCARE_WORDS):
        return 'skincare'
    return 'unknown'


def prepare_data():
    try:
        df = pd.read_csv(INPUT_FILE)
        df = df.rename(
            columns={'Product Name': 'full_name', 'Offer Price': 'price_value'})

        df['brand_name'] = df['full_name'].apply(
            lambda x: str(x).split()[0] if pd.notnull(x) else "Unknown")
        df['product_name'] = df['full_name']
        df['price_value'] = df['price_value'].str.replace(
            '₹', '', regex=False).str.replace(',', '', regex=False)

        # Apply V3 Classifiers
        print("Running V3 Semantic Classifiers...")
        df['mst_level'] = df['product_name'].apply(classify_shade)
        df['category'] = df['product_name'].apply(classify_category)

        # Filter out junk
        df = df[df['category'].isin(['makeup', 'skincare'])]

        final_df = df[['brand_name', 'product_name',
                       'price_value', 'category', 'mst_level']]
        final_df.to_csv(OUTPUT_FILE, index=False)

        print(f"SUCCESS: Created {OUTPUT_FILE}")
        print("\nDatabase Split:")
        print(final_df['category'].value_counts())

    except Exception as e:
        print(f"FAILED: {str(e)}")


if __name__ == "__main__":
    prepare_data()

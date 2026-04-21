import pandas as pd
import os
from nlp_module import train_nlp_model, semantic_search

df_catalog = None


def load_product_catalog():
    global df_catalog
    file_path = os.path.join(os.path.dirname(
        __file__), '..', 'data', 'nykaa_cleaned_v3.csv')
    if os.path.exists(file_path):
        df_catalog = pd.read_csv(file_path)
        df_catalog['price_value'] = pd.to_numeric(
            df_catalog['price_value'], errors='coerce').fillna(0)
        print(f"V4.1 Engine Booting: Loading {len(df_catalog)} products...")
        train_nlp_model(df_catalog)


def generate_routine(monk_level, texture_analysis, user_text):
    global df_catalog
    if df_catalog is None:
        load_product_catalog()

    pref_lower = user_text.lower()

    # 1. HYBRID LOGIC: Hard Budget Constraints
    # TF-IDF cannot understand "cheap", so we intercept it mathematically before doing NLP
    max_price = 10000  # default
    if any(w in pref_lower for w in ['broke', 'cheap', 'affordable', 'budget']):
        max_price = 500
    elif any(w in pref_lower for w in ['luxury', 'premium', 'expensive']):
        max_price = 10000  # allow anything, or set minimum

    df_skincare = df_catalog[(df_catalog['category'] == 'skincare') & (
        df_catalog['price_value'] <= max_price)]
    df_makeup = df_catalog[(df_catalog['category'] == 'makeup') & (
        df_catalog['price_value'] <= max_price)]

    # 2. HYBRID LOGIC: Query Expansion (Fixing the "Shiny Foot" Bug)
    # We translate user complaints into positive cosmetic targets and strip negative buzzwords.
    expanded_query = pref_lower

    if "shiny" in pref_lower or "disco" in pref_lower or "greasy" in pref_lower or "oily" in pref_lower:
        expanded_query += " matte oil-free oil-control salicylic clearing"
        # Crucial: Remove the word "shiny" so TF-IDF doesn't match "Shiny Foot Peel"
        expanded_query = expanded_query.replace(
            "shiny", "").replace("disco", "")

    if "dry" in pref_lower or "flake" in pref_lower:
        expanded_query += " hydrating moisturizing hyaluronic ceramide"

    routine = []

    # --- STEP 1: PREP & TREAT ---
    prep_query = f"{expanded_query} face wash cleanser purify"
    prep_match = semantic_search(prep_query, df_skincare, top_n=1)

    if not prep_match.empty:
        step1 = prep_match.iloc[0]
        routine.append({"step": "1. PREP & TREAT", "brand": step1['brand_name'],
                       "product_name": step1['product_name'], "price": f"₹{int(step1['price_value'])}"})

    # --- STEP 2: PROTECT ---
    protect_query = f"{expanded_query} moisturizer hydration sunscreen SPF"
    protect_match = semantic_search(protect_query, df_skincare, top_n=1)

    if not protect_match.empty:
        step2 = protect_match.iloc[0]
        routine.append({"step": "2. PROTECT", "brand": step2['brand_name'],
                       "product_name": step2['product_name'], "price": f"₹{int(step2['price_value'])}"})

    # --- STEP 3: BASE MAKEUP MATCH ---
    shade_match = df_makeup[(df_makeup['mst_level'] == monk_level) & (
        df_makeup['product_name'].str.contains('foundation|bb cream|cc cream|compact', case=False))]

    texture_context = "matte blur full coverage" if "Textured" in texture_analysis else "dewy sheer luminous"
    finish_query = f"{expanded_query} {texture_context} base makeup"

    finish_match = semantic_search(finish_query, shade_match, top_n=1)

    if not finish_match.empty:
        step3 = finish_match.iloc[0]
        routine.append({"step": f"3. BASE MATCH ({monk_level})",
                       "brand": step3['brand_name'], "product_name": step3['product_name'], "price": f"₹{int(step3['price_value'])}"})

    return routine

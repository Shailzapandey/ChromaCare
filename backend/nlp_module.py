import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Global variables to hold the trained NLP models in memory
vectorizer = None
tfidf_matrix = None
product_indices = None


def train_nlp_model(df_catalog):
    """
    Trains the TF-IDF vectorizer on the product names.
    In a real system, you would train this on product descriptions/ingredients.
    """
    global vectorizer, tfidf_matrix, product_indices

    # We combine brand, name, and category to create a "document" for each product
    documents = (df_catalog['category'] + " " + df_catalog['brand_name'] +
                 " " + df_catalog['product_name']).fillna("")

    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(documents)
    product_indices = df_catalog.index.tolist()
    print(
        f"NLP Module: TF-IDF Vectorizer trained on {len(documents)} products.")


def semantic_search(user_query, df_subset, top_n=1):
    """
    Uses Cosine Similarity to find products that semantically match the user's query,
    rather than relying on hardcoded exact string matches.
    """
    global vectorizer, tfidf_matrix
    if vectorizer is None:
        return pd.DataFrame()  # Model not trained

    # Convert the user's text into a vector
    query_vector = vectorizer.transform([user_query])

    # We only want to calculate similarity for the subset of products passed to us
    # (e.g., only the MST 07 foundations, or only the oily skincare)
    subset_indices = df_subset.index.tolist()

    # If the subset is empty, return empty
    if not subset_indices:
        return pd.DataFrame()

    # Get the original matrix rows corresponding to our subset
    # To do this efficiently, we map subset indices to their position in the global tfidf_matrix
    # (Assuming indices are sequential 0 to N. If not, reset_index is needed before training)
    subset_matrix = tfidf_matrix[subset_indices]

    # Calculate Cosine Similarity between the user query and the subset products
    similarity_scores = cosine_similarity(
        query_vector, subset_matrix).flatten()

    # Get the top N indices
    best_match_relative_indices = similarity_scores.argsort()[-top_n:][::-1]

    # Only return matches if the similarity score is above a threshold (e.g., > 0.0)
    valid_matches = []
    for idx in best_match_relative_indices:
        if similarity_scores[idx] > 0.0:
            original_idx = subset_indices[idx]
            valid_matches.append(original_idx)

    if not valid_matches:
        # Fallback if the user typed gibberish that matches nothing
        return df_subset.sample(min(top_n, len(df_subset)))

    return df_subset.loc[valid_matches]

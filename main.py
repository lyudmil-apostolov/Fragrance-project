from preprocessing import load_and_preprocess
from models import (build_tfidf, build_multihot,
                    recommend, recommend_multihot, recommend_hybrid)

# Loading and preprocessing
df, COMPOUND_NOTES, STOPWORDS, preserve_compounds = load_and_preprocess("data/fra_cleaned.csv")
print(f"Dataset loaded: {len(df)} perfumes")

# Building models

tfidf, tfidf_matrix = build_tfidf(df)
mlb, multihot_matrix = build_multihot(df)

# Comparison test - same queries with both models

print("\n--- Query: rose, oud, sandalwood ---")

print("\nTF-IDF content model:")
print(recommend(
    ["rose", "oud", "sandalwood"],
    df, tfidf, tfidf_matrix, STOPWORDS, preserve_compounds
))

print("\nMulti-hot model:")
print(recommend_multihot(
    ["rose", "oud", "sandalwood"],
    df, mlb, multihot_matrix, STOPWORDS, preserve_compounds
))

print("\nHybrid model:")
print(recommend_hybrid(
    ["rose", "oud", "sandalwood"],
    df, tfidf, tfidf_matrix, STOPWORDS, preserve_compounds
))

print("\n--- Query: bergamot, lemon, vetiver (men only) ---")

print("\nTF-IDF content model:")
print(recommend(
    ["bergamot", "lemon", "vetiver"],
    df, tfidf, tfidf_matrix, STOPWORDS, preserve_compounds,
    gender="men"
))

print("\nMulti-hot model:")
print(recommend_multihot(
    ["bergamot", "lemon", "vetiver"],
    df, mlb, multihot_matrix, STOPWORDS, preserve_compounds,
    gender="men"
))

print("\n--- Query: hedione, cashmeran, ambergris ---")

print("\nTF-IDF content model:")
print(recommend(
    ["hedione", "cashmeran", "ambergris"],
    df, tfidf, tfidf_matrix, STOPWORDS, preserve_compounds
))

print("\nMulti-hot model:")
print(recommend_multihot(
    ["hedione", "cashmeran", "ambergris"],
    df, mlb, multihot_matrix, STOPWORDS, preserve_compounds
))
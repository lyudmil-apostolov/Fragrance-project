import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from models import (build_tfidf, build_multihot,
                    recommend, recommend_multihot, recommend_hybrid)
from preprocessing import load_and_preprocess

# =============================================================================
# LOAD DATA AND BUILD MODELS
# =============================================================================

df, COMPOUND_NOTES, STOPWORDS, preserve_compounds = load_and_preprocess("data/fra_cleaned.csv")
tfidf, tfidf_matrix   = build_tfidf(df)
mlb, multihot_matrix  = build_multihot(df)

# =============================================================================
# TEST QUERIES
# A mix of common, niche, and gendered queries to stress-test both models
# =============================================================================

TEST_QUERIES = [
    ["rose", "oud", "sandalwood"],
    ["bergamot", "lemon", "vetiver"],
    ["vanilla", "musk", "amber"],
    ["hedione", "cashmeran", "ambergris"],
    ["iris", "violet", "orris_root"],
    ["patchouli", "leather", "tobacco"],
    ["jasmine", "tuberose", "ylang"],
    ["cedar", "pine", "juniper"],
    ["grapefruit", "mandarin", "neroli"],
    ["oud", "rose", "saffron"],
]

# Metric 1 - Catalog coverage
# what percentage of the 24,063 perfumes ever appear in recommendations
# across all test queries


def compute_coverage(queries, df, recommend_fn, recommend_kwargs, top_n=10):
    all_recommended = set()
    total = len(df)

    for query in queries:
        results = recommend_fn(query, df=df, top_n=top_n, **recommend_kwargs)
        all_recommended.update(results["Perfume"].tolist())

    coverage = len(all_recommended) / total * 100
    return round(coverage, 3), len(all_recommended)

# Metric 2 - Intra-list diversity
# How different are the results from each other within a single query
# Measured as the average pairwise cosine distance between recommended items
# Distance = 1 - similarity, so higher = more diverse

def compute_diversity(queries, df, tfidf_matrix_ref, recommend_fn,
                      recommend_kwargs, top_n=10):
    diversities = []

    for query in queries:
        results = recommend_fn(query, df=df, top_n=top_n, **recommend_kwargs)
        indices = results.index.tolist()

        if len(indices) < 2:
            continue

        # Get TF-IDF vectors for recommended perfumes
        item_vectors = tfidf_matrix_ref[indices]
        sim_matrix = cosine_similarity(item_vectors, item_vectors)

        # Average pairwise distance (exclude diagonal)
        n = len(indices)
        total_dist = 0
        count = 0
        for i in range(n):
            for j in range(i + 1, n):
                total_dist += (1 - sim_matrix[i][j])
                count += 1

        avg_diversity = total_dist / count if count > 0 else 0
        diversities.append(avg_diversity)

    return round(np.mean(diversities), 4)

# Mean similarity score - average confidence of recommendations across all queries

def compute_mean_similarity(queries, df, recommend_fn, recommend_kwargs, top_n=10):
    all_scores = []

    for query in queries:
        results = recommend_fn(query, df=df, top_n=top_n, **recommend_kwargs)
        all_scores.extend(results["similarity"].tolist())

    return round(np.mean(all_scores), 4)

# Running evaluation for all three models

models = {
    "TF-IDF content": {
        "fn": recommend,
        "kwargs": {
            "tfidf": tfidf,
            "tfidf_matrix": tfidf_matrix,
            "STOPWORDS": STOPWORDS,
            "preserve_compounds": preserve_compounds
        }
    },
    "Multi-hot": {
        "fn": recommend_multihot,
        "kwargs": {
            "mlb": mlb,
            "multihot_matrix": multihot_matrix,
            "STOPWORDS": STOPWORDS,
            "preserve_compounds": preserve_compounds
        }
    },
    "Hybrid (TF-IDF + Bayesian)": {
        "fn": recommend_hybrid,
        "kwargs": {
            "tfidf": tfidf,
            "tfidf_matrix": tfidf_matrix,
            "STOPWORDS": STOPWORDS,
            "preserve_compounds": preserve_compounds
        }
    }
}

print("=" * 65)
print(f"{'Model':<30} {'Coverage %':>10} {'Diversity':>10} {'Mean Sim':>10}")
print("=" * 65)

results_summary = {}

for model_name, model_config in models.items():
    fn = model_config["fn"]
    kwargs = model_config["kwargs"]

    coverage_pct, coverage_n = compute_coverage(
        TEST_QUERIES, df, fn, kwargs)
    diversity = compute_diversity(
        TEST_QUERIES, df, tfidf_matrix, fn, kwargs)
    mean_sim = compute_mean_similarity(
        TEST_QUERIES, df, fn, kwargs)

    results_summary[model_name] = {
        "coverage_pct": coverage_pct,
        "coverage_n": coverage_n,
        "diversity": diversity,
        "mean_sim": mean_sim
    }

    print(f"{model_name:<30} {coverage_pct:>9}% {diversity:>10} {mean_sim:>10}")

print("=" * 65)
print()

# Per-query breakdown - Shows how each model performs on each individual query

print("Per-query similarity scores:")
print(f"{'Query':<40} {'TF-IDF':>8} {'Multi-hot':>10} {'Hybrid':>8}")
print("-" * 70)

for query in TEST_QUERIES:
    query_str = ", ".join(query)[:38]

    tfidf_results  = recommend(query, df=df, top_n=10,
                               tfidf=tfidf, tfidf_matrix=tfidf_matrix,
                               STOPWORDS=STOPWORDS,
                               preserve_compounds=preserve_compounds)
    mh_results     = recommend_multihot(query, df=df, top_n=10,
                                        mlb=mlb,
                                        multihot_matrix=multihot_matrix,
                                        STOPWORDS=STOPWORDS,
                                        preserve_compounds=preserve_compounds)
    hybrid_results = recommend_hybrid(query, df=df, top_n=10,
                                      tfidf=tfidf,
                                      tfidf_matrix=tfidf_matrix,
                                      STOPWORDS=STOPWORDS,
                                      preserve_compounds=preserve_compounds)

    tfidf_mean  = tfidf_results["similarity"].mean().round(4)
    mh_mean     = mh_results["similarity"].mean().round(4)
    hybrid_mean = hybrid_results["similarity"].mean().round(4)

    print(f"{query_str:<40} {tfidf_mean:>8} {mh_mean:>10} {hybrid_mean:>8}")

print()
print("Note: Hybrid mean similarity uses the similarity column,")
print("not the hybrid_score column, for fair comparison.")

print("Jaccard overlap between TF-IDF and multi-hot per query:")
print(f"{'Query':<40} {'Overlap':>8} {'Jaccard':>8}")
print("-" * 58)

for query in TEST_QUERIES:
    query_str = ", ".join(query)[:38]

    tfidf_results = recommend(query, df=df, top_n=10,
                              tfidf=tfidf, tfidf_matrix=tfidf_matrix,
                              STOPWORDS=STOPWORDS,
                              preserve_compounds=preserve_compounds)
    mh_results    = recommend_multihot(query, df=df, top_n=10,
                                       mlb=mlb,
                                       multihot_matrix=multihot_matrix,
                                       STOPWORDS=STOPWORDS,
                                       preserve_compounds=preserve_compounds)

    tfidf_set = set(tfidf_results["Perfume"].tolist())
    mh_set    = set(mh_results["Perfume"].tolist())

    overlap  = len(tfidf_set & mh_set)
    jaccard  = round(overlap / len(tfidf_set | mh_set), 3)

    print(f"{query_str:<40} {overlap:>8} {jaccard:>8}")
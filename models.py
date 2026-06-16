import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MultiLabelBinarizer

# Building a TF-IDF Matrix


def build_tfidf(df):
    tfidf = TfidfVectorizer()
    tfidf_matrix = tfidf.fit_transform(df["all_notes_str"])
    print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")
    print(f"Vocabulary size: {len(tfidf.vocabulary_)}")
    return tfidf, tfidf_matrix

# Content-based recommendation

def recommend(query_notes, df, tfidf, tfidf_matrix,
              STOPWORDS, preserve_compounds,
              top_n=10, gender=None, min_rating=None, min_votes=None):

    query_str = preserve_compounds(" ".join(query_notes).lower())
    query_str = re.sub(r"[^\w\s]", "", query_str)
    query_tokens = [t for t in query_str.split() if len(t) > 2 and t not in STOPWORDS]
    query_clean = " ".join(query_tokens)

    query_vec = tfidf.transform([query_clean])
    scores = cosine_similarity(query_vec, tfidf_matrix).flatten()

    results = df.copy()
    results["similarity"] = scores

    if gender:
        results = results[results["Gender"] == gender.lower()]
    if min_rating is not None:
        results = results[results["Rating Value"] >= min_rating]
    if min_votes is not None:
        results = results[results["Rating Count"] >= min_votes]

    results = results.sort_values("similarity", ascending=False).head(top_n)
    return results[["Perfume", "Brand", "Gender", "Rating Value",
                     "Rating Count", "similarity"]].reset_index(drop=True)

# Hybrid recommendation

def recommend_hybrid(query_notes, df, tfidf, tfidf_matrix,
                     STOPWORDS, preserve_compounds,
                     top_n=10, sim_weight=0.7, rating_weight=0.3,
                     gender=None, min_rating=None, min_votes=None):

    query_str = preserve_compounds(" ".join(query_notes).lower())
    query_str = re.sub(r"[^\w\s]", "", query_str)
    query_tokens = [t for t in query_str.split() if len(t) > 2 and t not in STOPWORDS]
    query_clean = " ".join(query_tokens)

    query_vec = tfidf.transform([query_clean])
    scores = cosine_similarity(query_vec, tfidf_matrix).flatten()

    candidates = df.copy()
    candidates["similarity"] = scores

    if gender:
        candidates = candidates[candidates["Gender"] == gender.lower()]
    if min_rating is not None:
        candidates = candidates[candidates["Rating Value"] >= min_rating]
    if min_votes is not None:
        candidates = candidates[candidates["Rating Count"] >= min_votes]

    candidates = candidates.sort_values("similarity", ascending=False).head(top_n * 5)

    max_r = candidates["bayesian_rating"].max()
    min_r = candidates["bayesian_rating"].min()

    if max_r > min_r:
        candidates["rating_norm"] = (
            (candidates["bayesian_rating"] - min_r) / (max_r - min_r)
        )
    else:
        candidates["rating_norm"] = 0.5

    candidates["hybrid_score"] = (
        sim_weight * candidates["similarity"] +
        rating_weight * candidates["rating_norm"]
    )

    results = candidates.sort_values("hybrid_score", ascending=False).head(top_n)
    return results[["Perfume", "Brand", "Gender", "Rating Value",
                     "Rating Count", "similarity", "hybrid_score"]].reset_index(drop=True)


# Building multi-hot matrix


def build_multihot(df):
    mlb = MultiLabelBinarizer()
    multihot_matrix = mlb.fit_transform(df["all_notes"])
    print(f"Multi-hot matrix shape: {multihot_matrix.shape}")
    print(f"Vocabulary size: {len(mlb.classes_)}")
    return mlb, multihot_matrix

# MULTI-HOT CONTENT RECOMMENDATION Multi-hot content recommendation

def recommend_multihot(query_notes, df, mlb, multihot_matrix,
                       STOPWORDS, preserve_compounds,
                       top_n=10, gender=None, min_rating=None, min_votes=None):

    # Clean query the same way as the dataset
    query_str = preserve_compounds(" ".join(query_notes).lower())
    query_str = re.sub(r"[^\w\s]", "", query_str)
    query_tokens = [t for t in query_str.split() if len(t) > 2 and t not in STOPWORDS]

    # Transform query into multi-hot space
    query_vec = mlb.transform([query_tokens])

    # Compute similarity
    scores = cosine_similarity(query_vec, multihot_matrix).flatten()

    results = df.copy()
    results["similarity"] = scores

    if gender:
        results = results[results["Gender"] == gender.lower()]
    if min_rating is not None:
        results = results[results["Rating Value"] >= min_rating]
    if min_votes is not None:
        results = results[results["Rating Count"] >= min_votes]

    results = results.sort_values("similarity", ascending=False).head(top_n)
    return results[["Perfume", "Brand", "Gender", "Rating Value",
                     "Rating Count", "similarity"]].reset_index(drop=True)

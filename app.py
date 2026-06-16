import streamlit as st
import pandas as pd
import re
from preprocessing import load_and_preprocess
from models import (build_tfidf, build_multihot,
                    recommend, recommend_multihot, recommend_hybrid)

# Page configuration

st.set_page_config(
    page_title="Fragrance Recommender",
    page_icon="data/icon.jpg",
    layout="wide"
)

# Load data and build models

@st.cache_resource
def load_models():
    df, COMPOUND_NOTES, STOPWORDS, preserve_compounds = load_and_preprocess(
        "data/fra_cleaned.csv"
    )
    tfidf, tfidf_matrix  = build_tfidf(df)
    mlb, multihot_matrix = build_multihot(df)
    return df, STOPWORDS, preserve_compounds, tfidf, tfidf_matrix, mlb, multihot_matrix

df, STOPWORDS, preserve_compounds, tfidf, tfidf_matrix, mlb, multihot_matrix = load_models()

def query_has_known_notes(query_notes, tfidf_vocab, preserve_compounds, STOPWORDS):
    known = []
    for note in query_notes:
        note_clean = preserve_compounds(note.strip().lower())
        note_clean = re.sub(r"[^\w\s]", "", note_clean)
        tokens = [t for t in note_clean.split() if len(t) > 2 and t not in STOPWORDS]
        for token in tokens:
            if token in tfidf_vocab:
                known.append(token)
    return known

# Header

st.title("Fragrance Recommender")
st.markdown("Enter fragrance notes you enjoy and discover perfumes that match your preferences.")
st.markdown("---")

# Sidebar - controls

st.sidebar.header("Search settings")

with st.sidebar.form(key="search_form"):
    notes_input = st.text_input(
        "Enter fragrance notes",
        placeholder="e.g. rose, oud, sandalwood",
        help="Separate notes with commas"
    )

    model_choice = st.selectbox(
        "Recommendation model",
        ["Hybrid (recommended)", "TF-IDF content", "Multi-hot"],
        help="Hybrid combines note similarity with community ratings. TF-IDF uses note rarity weighting. Multi-hot treats all notes equally."
    )

    gender_filter = st.selectbox(
        "Gender",
        ["All", "Women", "Men", "Unisex"]
    )

    min_rating = st.slider(
        "Minimum rating",
        min_value=1.0,
        max_value=5.0,
        value=3.5,
        step=0.1,
        help="Filter out perfumes rated below this threshold"
    )

    min_votes = st.slider(
        "Minimum number of ratings",
        min_value=0,
        max_value=1000,
        value=50,
        step=10,
        help="Filter out perfumes with fewer than this many community ratings"
    )

    top_n = st.slider(
        "Number of results",
        min_value=5,
        max_value=50,
        value=10,
        step=5
    )

    submitted = st.form_submit_button("Find perfumes", type="primary")

if submitted:

    if not notes_input.strip():
        st.warning("Please enter at least one fragrance note.")

    else:
        query_notes = [n.strip().lower() for n in notes_input.split(",") if n.strip()]
        gender = None if gender_filter == "All" else gender_filter.lower()

        # Check query contains at least one known note
        tfidf_vocab = set(tfidf.vocabulary_.keys())
        known_notes = query_has_known_notes(query_notes, tfidf_vocab, preserve_compounds, STOPWORDS)

        if not known_notes:
            st.warning(
                f"None of your notes were recognised. "
                f"Try notes like: rose, oud, sandalwood, bergamot, vetiver, musk, amber."
            )
            st.stop()

        st.info(f"Recognised notes: {', '.join(known_notes)}")

        with st.spinner("Finding recommendations..."):
            try:
                if model_choice == "TF-IDF content":
                    results = recommend(
                        query_notes, df=df,
                        tfidf=tfidf, tfidf_matrix=tfidf_matrix,
                        STOPWORDS=STOPWORDS,
                        preserve_compounds=preserve_compounds,
                        top_n=top_n, gender=gender,
                        min_rating=min_rating, min_votes=min_votes
                    )
                    score_col = "similarity"

                elif model_choice == "Multi-hot":
                    results = recommend_multihot(
                        query_notes, df=df,
                        mlb=mlb, multihot_matrix=multihot_matrix,
                        STOPWORDS=STOPWORDS,
                        preserve_compounds=preserve_compounds,
                        top_n=top_n, gender=gender,
                        min_rating=min_rating, min_votes=min_votes
                    )
                    score_col = "similarity"

                else:
                    results = recommend_hybrid(
                        query_notes, df=df,
                        tfidf=tfidf, tfidf_matrix=tfidf_matrix,
                        STOPWORDS=STOPWORDS,
                        preserve_compounds=preserve_compounds,
                        top_n=top_n, gender=gender,
                        min_rating=min_rating, min_votes=min_votes
                    )
                    score_col = "hybrid_score"

            except Exception as e:
                st.error(f"Something went wrong: {e}")
                st.stop()

        if results.empty:
            MIN_SIMILARITY_THRESHOLD = 0.2

            if results.empty:
                st.warning("No perfumes found with those filters. Try relaxing the minimum rating or votes.")
                st.stop()

            score_col_check = "hybrid_score" if model_choice == "Hybrid (recommended)" else "similarity"
            results = results[results[score_col_check] >= MIN_SIMILARITY_THRESHOLD]

            if results.empty:
                st.warning(
                    "No meaningful matches found for your query. Try different or more specific fragrance notes.")
                st.stop()

        st.subheader(f"Top {len(results)} recommendations for: *{', '.join(query_notes)}*")
        st.markdown(f"Model: **{model_choice}** | Gender: **{gender_filter}** | Min rating: **{min_rating}** | Min votes: **{min_votes}**")
        st.markdown("---")

        for i, row in results.iterrows():
            with st.container():
                col1, col2, col3, col4 = st.columns([3, 2, 1, 1])

                with col1:
                    name = row["Perfume"].replace("-", " ").title()
                    # Pull Fragrantica URL from dataframe
                    url_match = df[df["Perfume"] == row["Perfume"]]["url"].values
                    if len(url_match) > 0 and pd.notna(url_match[0]):
                        st.markdown(f"**{i + 1}. [{name}]({url_match[0]})**")
                    else:
                        st.markdown(f"**{i + 1}. {name}**")

                with col2:
                    brand = row["Brand"].replace("-", " ").title()
                    st.markdown(f"{brand}")

                with col3:
                    st.markdown(f"★ {row['Rating Value']:.2f} ({int(row['Rating Count'])} votes)")

                with col4:
                    score = row[score_col]
                    st.markdown(f"Match: {score:.3f}")

                perfume_notes = df[df["Perfume"] == row["Perfume"]]["all_notes_str"].values
                if len(perfume_notes) > 0:
                    notes_display = ", ".join(perfume_notes[0].split())
                    st.caption(f"Notes: {notes_display}")

                st.markdown("---")

        st.subheader("Result summary")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Results found", len(results))
        with col2:
            st.metric("Average rating", f"{results['Rating Value'].mean():.2f}")
        with col3:
            st.metric(f"Average {score_col}", f"{results[score_col].mean():.3f}")

else:
    st.info("Enter your favourite fragrance notes in the sidebar and click Find perfumes to get started.")

    st.markdown("### How to use this tool")
    st.markdown("""
    1. **Enter notes** — type fragrance notes separated by commas. For example: *rose, oud, sandalwood*
    2. **Choose a model** — Hybrid is recommended for best results
    3. **Set filters** — filter by gender, minimum rating, and minimum number of community votes
    4. **Click Find perfumes** — your recommendations appear here
    """)

    st.markdown("### Example searches")
    examples = {
        "Classic oriental": "rose, oud, sandalwood, amber",
        "Fresh citrus": "bergamot, lemon, grapefruit, neroli",
        "Woody aromatic": "cedar, vetiver, patchouli, tobacco",
        "Floral powdery": "iris, violet, jasmine, musk",
        "Technical niche": "hedione, cashmeran, ambergris"
    }
    for label, notes in examples.items():
        st.markdown(f"- **{label}**: *{notes}*")
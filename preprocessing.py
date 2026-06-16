import pandas as pd
import re
from collections import Counter


def load_and_preprocess(filepath="data/fra_cleaned.csv"):

    df = pd.read_csv(filepath, encoding="latin-1", sep=";", on_bad_lines="skip")

    # Fixing data types

    df["Rating Value"] = df["Rating Value"].str.replace(",", ".", regex=False)
    df["Rating Value"] = pd.to_numeric(df["Rating Value"], errors="coerce")
    df["Rating Count"] = pd.to_numeric(df["Rating Count"], errors="coerce")

    # Bayesian rating

    C = df["Rating Value"].mean()
    m = df["Rating Count"].quantile(0.25)
    # bayesian = (votes / (votes + m)) × raw_rating + (m / (votes + m)) × global_mean
    df["bayesian_rating"] = (
        (df["Rating Count"] / (df["Rating Count"] + m)) * df["Rating Value"] +
        (m / (df["Rating Count"] + m)) * C
    )

    # Dropping the unusable columns in the dataset - perfumer2 is 94% null and year is not relevant

    df = df.drop(columns=["Perfumer2", "Year"])

    # Extracting notes would split after a space so notes consisting of multiple words would be left out
    # We create the exceptions in the compound_notes 
    COMPOUND_NOTES = [
        "tonka bean", "black pepper", "pink pepper", "white pepper",
        "orange blossom", "white musk", "black currant", "red berries",
        "iris root", "orris root", "ambrette seed", "grey amber",
        "sea salt", "rock rose", "vetiver root", "white flowers",
        "cherry blossom", "white rose", "white cedar", "white sandalwood",
        "woody notes", "citrus notes", "green notes", "floral notes",
        "spicy notes", "amber notes", "fruity notes", "powdery notes",
        "bulgarian rose", "egyptian jasmine", "blood orange",
        "blonde woods", "red apple", "green apple", "white tea",
        "black tea", "green tea", "oud wood", "rose wood",
        "atlas cedar", "virginia cedar", "cashmeran wood",
        "ambergris", "labdanum absolute", "benzyl benzoate",
        "iso super", "hedione", "cashmeran", "iso e super"
    ]

    STOPWORDS = {
        "notes", "and", "the", "with", "extract",
        "oil", "bean", "black", "pink", "green", "blue",
        "white", "absolute", "accord", "tincture", "essence"
    }

    def preserve_compounds(text):
        text = text.lower()
        for compound in COMPOUND_NOTES:
            text = text.replace(compound, compound.replace(" ", "_"))
        return text

    def normalize_notes(text):
        if pd.isna(text):
            return []
        text = preserve_compounds(str(text))
        cleaned = re.sub(r"[^\w\s]", "", text).lower()
        tokens = [t.strip() for t in cleaned.split() if len(t.strip()) > 2]
        tokens = [t for t in tokens if t not in STOPWORDS]
        return tokens

    df["top_clean"]    = df["Top"].apply(normalize_notes)
    df["middle_clean"] = df["Middle"].apply(normalize_notes)
    df["base_clean"]   = df["Base"].apply(normalize_notes)

    df["all_notes"]     = df["top_clean"] + df["middle_clean"] + df["base_clean"]
    df["all_notes_str"] = df["all_notes"].apply(lambda x: " ".join(x))

    # Drop rows with no notes
    df = df[df["all_notes_str"].str.strip() != ""].reset_index(drop=True)

    return df, COMPOUND_NOTES, STOPWORDS, preserve_compounds
# This file is for analysis and charts of the used dataset (Taken from Kaggle.com)
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
import re
from preprocessing import load_and_preprocess

df, COMPOUND_NOTES, STOPWORDS, preserve_compounds = load_and_preprocess("data/fra_cleaned.csv")

# Basic shape & quality

print("Shape:", df.shape)
print()
print("Data types:")
print(df.dtypes)
print()
print("Null counts:")
print(df.isnull().sum())
print()

# Rating analysis

print("Rating Value statistics:")
print(df["Rating Value"].describe())
print()
print(f"Perfumes rated below 3.0: {(df['Rating Value'] < 3.0).sum()}")
print()
print("Rating Count statistics:")
print(df["Rating Count"].describe())
print()

print("Bayesian rating statistics:")
print(df["bayesian_rating"].describe())
print()

df["rating_correction"] = df["bayesian_rating"] - df["Rating Value"]

print("Biggest upward corrections:")
print(df[["Perfume", "Brand", "Rating Value", "Rating Count",
          "bayesian_rating", "rating_correction"]]
      .sort_values("rating_correction", ascending=False)
      .head(10).to_string())
print()

print("Biggest downward corrections:")
print(df[["Perfume", "Brand", "Rating Value", "Rating Count",
          "bayesian_rating", "rating_correction"]]
      .sort_values("rating_correction")
      .head(10).to_string())
print()

# Gender distribution

print("Gender distribution (%):")
print((df["Gender"].value_counts() / len(df) * 100).round(1))
print()

# Notes vocabulary

def extract_notes_clean(series):
    all_notes = []
    for entry in series.dropna():
        text = preserve_compounds(str(entry))
        cleaned = re.sub(r"[^\w\s]", "", text).lower()
        tokens = [t.strip() for t in cleaned.split() if len(t.strip()) > 2]
        tokens = [t for t in tokens if t not in STOPWORDS]
        all_notes.extend(tokens)
    return Counter(all_notes)

top_counter    = extract_notes_clean(df["Top"])
mid_counter    = extract_notes_clean(df["Middle"])
base_counter   = extract_notes_clean(df["Base"])
all_notes_combined = top_counter + mid_counter + base_counter

print(f"Unique top notes:     {len(top_counter)}")
print(f"Unique middle notes:  {len(mid_counter)}")
print(f"Unique base notes:    {len(base_counter)}")
print(f"Unique notes overall: {len(all_notes_combined)}")
print()
print("Top 20 most frequent notes:")
for note, count in all_notes_combined.most_common(20):
    print(f"  {note:<25} {count}")
print()


# Rating distribution chart

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
df["Rating Value"].dropna().plot.hist(
    bins=30, ax=axes[0], color="steelblue", edgecolor="white")
axes[0].set_title("Rating value distribution")
axes[0].set_xlabel("Rating")
df["Rating Count"].dropna().apply(lambda x: min(x, 500)).plot.hist(
    bins=30, ax=axes[1], color="coral", edgecolor="white")
axes[1].set_title("Rating count distribution (capped at 500)")
axes[1].set_xlabel("Number of ratings")
plt.tight_layout()
plt.savefig("data/ratings_distribution.png", dpi=150)
plt.show()

# Notes per layer chart
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for ax, counter, title, color in zip(
    axes,
    [top_counter, mid_counter, base_counter],
    ["Top notes", "Middle notes", "Base notes"],
    ["#e07b54", "#c084a0", "#6b8cba"]
):
    notes, counts = zip(*counter.most_common(15))
    ax.barh(notes[::-1], counts[::-1], color=color, edgecolor="white")
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("Frequency")
plt.suptitle("Top 15 notes per fragrance layer", fontsize=15, y=1.02)
plt.tight_layout()
plt.savefig("data/note_frequencies.png", dpi=150)
plt.show()

# Gender distribution chart
df["Gender"].value_counts().plot.bar(
    figsize=(6, 4), color="mediumpurple", edgecolor="white")
plt.title("Perfumes by gender")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("data/gender_distribution.png", dpi=150)
plt.show()

print("All charts saved to data/")
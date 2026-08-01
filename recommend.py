
Dataset: TMDB 5000 Movie Dataset (Kaggle)
https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata

Usage:
    python recommend.py "The Dark Knight"
"""

import sys
import ast
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


def load_data(movies_path="tmdb_5000_movies.csv"):
    """Load and clean the TMDB movies dataset."""
    df = pd.read_csv(movies_path)

    # Keep only the columns we need
    df = df[["id", "title", "genres", "keywords", "overview"]].copy()
    df["overview"] = df["overview"].fillna("")

    def parse_json_column(text):
        """Convert TMDB's stringified list-of-dicts columns into plain text."""
        try:
            items = ast.literal_eval(text)
            return " ".join(item["name"].replace(" ", "") for item in items)
        except (ValueError, SyntaxError, TypeError):
            return ""

    df["genres_clean"] = df["genres"].apply(parse_json_column)
    df["keywords_clean"] = df["keywords"].apply(parse_json_column)

    # Combine all text signals into a single "content" field per movie
    df["content"] = (
        df["overview"] + " " +
        df["genres_clean"] + " " +
        df["genres_clean"] + " " +   # weighted higher (counted twice)
        df["keywords_clean"]
    )

    df = df.dropna(subset=["title"]).reset_index(drop=True)
    return df


def build_similarity_matrix(df):
    """Vectorize movie content with TF-IDF and compute cosine similarity."""
    tfidf = TfidfVectorizer(stop_words="english", min_df=2)
    tfidf_matrix = tfidf.fit_transform(df["content"])
    similarity = linear_kernel(tfidf_matrix, tfidf_matrix)
    return similarity


def recommend(title, df, similarity, top_n=10):
    """Return the top_n movies most similar to the given title."""
    matches = df[df["title"].str.lower() == title.lower()]
    if matches.empty:
        # Fallback: partial match
        matches = df[df["title"].str.lower().str.contains(title.lower())]
        if matches.empty:
            raise ValueError(f"'{title}' not found in dataset.")

    idx = matches.index[0]
    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    scores = [s for s in scores if s[0] != idx][:top_n]

    result = df.iloc[[s[0] for s in scores]][["title"]].copy()
    result["similarity_score"] = [round(s[1], 3) for s in scores]
    return result.reset_index(drop=True)


if __name__ == "__main__":
    movie_title = sys.argv[1] if len(sys.argv) > 1 else "Avatar"

    print("Loading dataset...")
    movies = load_data()

    print(f"Building similarity matrix for {len(movies)} movies...")
    sim_matrix = build_similarity_matrix(movies)

    print(f"\nTop recommendations for '{movie_title}':\n")
    try:
        recommendations = recommend(movie_title, movies, sim_matrix, top_n=10)
        print(recommendations.to_string(index=False))
    except ValueError as e:
        print(e)

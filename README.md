# Movie Recommendation System

I built this to understand how recommendation engines actually work under the hood, rather than just using scikit-learn as a black box. It's a content-based system — meaning it doesn't look at what other users liked, it looks at what a movie is actually *about* (genre, plot, keywords) and finds similar ones.

## What it does

Give it a movie title, and it returns the 10 movies most similar to it based on plot, genre, and keywords — not ratings or popularity.

Example: ask for "Inception" and it'll surface things like Minority Report, Mission: Impossible, and other genre/plot-similar sci-fi/thriller titles.

## How it works (in plain terms)

1. For every movie, I combined the genre tags, keywords, and plot overview into one block of text — basically a "profile" of what the movie is about.
2. I used **TF-IDF** to turn that text into numbers. TF-IDF is a way of scoring words by how important they are to a specific movie, while down-weighting generic words that show up everywhere (like "the" or "story").
3. Once every movie is represented as a vector of numbers, I used **cosine similarity** to measure how close two movies are to each other — the smaller the angle between their vectors, the more similar they are.
4. For any given movie, I just rank every other movie by similarity score and return the top 10.

## Dataset

I used the [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) from Kaggle — about 4,800 real movies with genre, keyword, and plot data.

To run this yourself:
1. Download `tmdb_5000_movies.csv` from the link above
2. Drop it in the same folder as `recommend.py`

## Tools used

- **Python** — Pandas for data handling, Scikit-learn for TF-IDF and similarity scoring
- Nothing fancy — no deep learning here, just classic NLP/vectorization, which is honestly all this problem needs

## How to run it

```bash
pip install -r requirements.txt
python recommend.py "Inception"
```

You'll get something like:

title  similarity_score
0 The Helix... Loaded 0.200
1 Cypher 0.165
2 Pandorum 0.161

## What I'd add if I kept working on this

- A simple UI (Streamlit) so it's not just a command-line tool
- Weighting cast/director more heavily — right now it's purely plot and genre based
- Comparing this content-based approach against a collaborative filtering version (based on user ratings instead of movie content) to see which gives better recommendations

"""
recommender.py
==============
Content-Based Filtering: TF-IDF + Cosine Similarity.

Alur:
  hasil klasifikasi gambar (mis. "mountain")
    -> query teks dari config.CLASS_QUERIES
    -> di-vektorisasi dengan TF-IDF yang sama dengan korpus destinasi
    -> cosine similarity terhadap semua destinasi
    -> Top-N destinasi
"""

from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

import config


class PlaceRecommender:
    def __init__(self, places: pd.DataFrame, max_features: int = 20000):
        required = {"name", "country", "category", "description", "text"}
        missing = required - set(places.columns)
        if missing:
            raise ValueError(f"DataFrame kurang kolom: {missing}. Gunakan prepare_places().")
        if places.empty:
            raise ValueError("Data destinasi kosong.")

        self.places = places.reset_index(drop=True)
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            lowercase=True,
            ngram_range=(1, 2),
            min_df=1,
            max_features=max_features,
            sublinear_tf=True,
        )
        self.matrix = self.vectorizer.fit_transform(self.places["text"])

    # ------------------------------------------------------------------
    def query_for_class(self, class_name: str) -> str:
        try:
            return config.CLASS_QUERIES[class_name]
        except KeyError:
            raise KeyError(
                f"Kelas '{class_name}' tidak ada di CLASS_QUERIES (config.py). "
                f"Kelas tersedia: {list(config.CLASS_QUERIES)}"
            )

    def recommend_from_text(
        self,
        query: str,
        top_n: int = 10,
        country: str | None = None,
        min_score: float = 0.0,
    ) -> pd.DataFrame:
        """Rekomendasi berdasarkan teks bebas."""
        q_vec = self.vectorizer.transform([query])
        scores = linear_kernel(q_vec, self.matrix).ravel()

        result = self.places.copy()
        result["similarity"] = scores
        if country:
            result = result[result["country"].str.casefold() == country.casefold()]
        result = result[result["similarity"] > min_score]
        result = result.sort_values("similarity", ascending=False).head(top_n)
        return result[["name", "country", "category", "description", "similarity"]].reset_index(drop=True)

    def recommend_from_class(
        self,
        class_name: str,
        top_n: int = 10,
        country: str | None = None,
        extra_keywords: str = "",
    ) -> pd.DataFrame:
        """Rekomendasi berdasarkan kelas hasil klasifikasi gambar."""
        query = self.query_for_class(class_name)
        if extra_keywords.strip():
            query = f"{query} {extra_keywords.strip()}"
        return self.recommend_from_text(query, top_n=top_n, country=country)

    def countries(self) -> list[str]:
        vals = self.places["country"].replace("", pd.NA).dropna().unique().tolist()
        return sorted(vals)

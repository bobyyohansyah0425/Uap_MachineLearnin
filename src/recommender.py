
from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

import config


# Pemetaan kelas gambar ke kelompok kategori destinasi
CLASS_CATEGORY_MAP = {
    "buildings": ["architecture", "culture", "religious"],
    "forest": ["nature"],
    "glacier": ["nature"],
    "mountain": ["nature"],
    "sea": ["coastal"],
    "street": ["urban", "culture"],
}


class PlaceRecommender:

    def __init__(
        self,
        places: pd.DataFrame,
        max_features: int = 20000
    ):

        required = {
            "name",
            "country",
            "category",
            "description",
            "text",
            "latitude",
            "longitude",
            "data_source",
        }

        missing = required - set(places.columns)

        if missing:
            raise ValueError(
                f"DataFrame kurang kolom: {missing}. "
                "Gunakan prepare_places()."
            )

        if places.empty:
            raise ValueError("Data destinasi kosong.")

        self.places = places.reset_index(drop=True).copy()

        # Normalisasi teks
        for col in ["name", "country", "category", "text"]:
            self.places[col] = (
                self.places[col]
                .fillna("")
                .astype(str)
                .str.strip()
            )

        # Pastikan category_group tersedia
        if "category_group" not in self.places.columns:
            self.places["category_group"] = "other"

        self.places["category_group"] = (
            self.places["category_group"]
            .fillna("other")
            .astype(str)
            .str.casefold()
            .str.strip()
        )

        # Pastikan description tidak kosong
        self.places["description"] = (
            self.places["description"]
            .fillna("")
            .astype(str)
        )

        # Buat teks pencarian tambahan
        self.places["search_text"] = (
            self.places["text"] + " "
            + self.places["name"] + " "
            + self.places["category"] + " "
            + self.places["category_group"]
        ).str.strip()

        self.vectorizer = TfidfVectorizer(
            stop_words=None,
            lowercase=True,
            ngram_range=(1, 2),
            min_df=1,
            max_features=max_features,
            sublinear_tf=True,
        )

        self.matrix = self.vectorizer.fit_transform(
            self.places["search_text"]
        )

    def query_for_class(self, class_name: str) -> str:

        try:
            return config.CLASS_QUERIES[class_name]
        except KeyError:
            raise KeyError(
                f"Kelas '{class_name}' tidak ditemukan. "
                f"Kelas tersedia: {list(config.CLASS_QUERIES)}"
            )

    def recommend_from_text(
        self,
        query: str,
        top_n: int = 10,
        country: str | None = None,
        min_score: float = 0.0,
        allowed_groups: list[str] | None = None,
    ) -> pd.DataFrame:

        if not query.strip():
            return pd.DataFrame()

        q_vec = self.vectorizer.transform([query])

        scores = linear_kernel(
            q_vec,
            self.matrix
        ).ravel()

        result = self.places.copy()
        result["similarity"] = scores

        # Filter negara
        if country:
            result = result[
                result["country"].str.casefold()
                == country.casefold()
            ]

        # Terapkan filter kategori jika ada hasil yang cocok.
        if allowed_groups:
            allowed = [
                group.casefold()
                for group in allowed_groups
            ]

            category_result = result[
                result["category_group"].isin(allowed)
            ]

            # Jika kategori tidak memiliki hasil,
            # gunakan hasil pencarian teks sebagai fallback.
            if not category_result.empty:
                result = category_result

        # Ambil hasil dengan skor kemiripan positif.
        result = result[
            result["similarity"] > min_score
        ]

        result = (
            result.sort_values(
                "similarity",
                ascending=False
            )
            .head(top_n)
        )

        output_columns = [
            "name",
            "country",
            "category",
            "category_group",
            "description",
            "latitude",
            "longitude",
            "similarity",
            "data_source",
        ]

        return result[output_columns].reset_index(drop=True)

    def recommend_from_class(
        self,
        class_name: str,
        top_n: int = 10,
        country: str | None = None,
        extra_keywords: str = "",
    ) -> pd.DataFrame:

        query = self.query_for_class(class_name)

        if extra_keywords.strip():
            query = f"{query} {extra_keywords.strip()}"

        allowed_groups = CLASS_CATEGORY_MAP.get(class_name)

        return self.recommend_from_text(
            query=query,
            top_n=top_n,
            country=country,
            allowed_groups=allowed_groups,
        )

    def countries(self) -> list[str]:

        vals = (
            self.places["country"]
            .fillna("")
            .astype(str)
            .str.strip()
        )

        return sorted(
            vals[vals != ""].unique().tolist()
        )

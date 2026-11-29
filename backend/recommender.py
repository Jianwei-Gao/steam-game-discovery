"""
recommender.py — Similar-game lookup over the description/review collection.

Usage:
    from recommender import GameRecommender

    rec = GameRecommender()
    rec.find_similar("portal 2", n=5)     # by name (case-insensitive)
    rec.find_similar(620, n=5)            # by appid
    rec.find_similar("620", n=5)          # appid as numeric string
"""

import pickle
import numpy as np 
import pandas as pd
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from fastapi import HTTPException, status

ZERO_GUARD = 1e-12
REVIEWS_PER_GAME = 10
REVIEW_COLS = [f"review_{i}" for i in range(1, REVIEWS_PER_GAME + 1)]
EMBEDDING_COLS = [f"review_{i}_embedding" for i in range(1, REVIEWS_PER_GAME + 1)]

FILE_DIR = Path(__file__).resolve().parent 
DATA_DIR = FILE_DIR / "data" / "steam_data"
DESC_CACHE_PATH = FILE_DIR / "cache" / "desc_cache.pkl"
REVIEW_CACHE_PATH = FILE_DIR / "cache" / "review_cache.pkl"

DF_DESCRIPTION_PATH = DATA_DIR / "descriptions.parquet"
DF_REVIEW_PATH = DATA_DIR / "reviews.parquet"
DF_DESCRIPTION_EMBEDDING_PATH = DATA_DIR / "descriptions_embedding.parquet"
DF_REVIEW_EMBEDDING_PATH = DATA_DIR / "reviews_embedding.parquet"

@dataclass
class ScoredPoint:
    id: int
    score: float = 0.0
    payload: dict[str, Any] = field(default_factory=dict)
    vector: np.ndarray | None = None
    version: int = 0

# def _cosine(a: np.ndarray, b: np.ndarray) -> float:
#     na = np.linalg.norm(a)
#     nb = np.linalg.norm(b)
#     if na < ZERO_GUARD or nb < ZERO_GUARD:
#         return 0.0
#     return float(np.dot(a,b)/(na * nb))

# def _pairwise_cosine(va: np.ndarray, vb: np.ndarray) -> np.ndarray:
#     """(na, nb) matrix of cos(va[i], vb[j])."""
#     va_norms = np.linalg.norm(va, axis=1, keepdims=True)
#     vb_norms = np.linalg.norm(vb, axis=1, keepdims=True)
#     return (va @ vb.T) / (va_norms * vb_norms.T + ZERO_GUARD)

def _read_parquet(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    if not path.exists():
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                            detail=f"Required data file missing: {path}")
    try:
        return pd.read_parquet(path, columns=columns)
    except (ValueError, KeyError):
        return pd.read_parquet(path)

def _vector_size(series: pd.Series) -> int:
    for v in series.to_numpy():
        if v is not None and not (isinstance(v, float) and pd.isna(v)):
            return len(v)
    raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                        detail="Could not determine embedding dimension (all values null).")

def _fill_f32(series: pd.Series, out: np.ndarray) -> np.ndarray:
    """Copy an object-dtype Series of vectors into a preallocated float32 (n, d) buffer."""
    arr = series.to_numpy()
    for i in range(arr.shape[0]):
        out[i] = arr[i]
    return out

def _dump_cache(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


class GameRecommender:
    def __init__(self):
        self._name_to_appid: dict[str, int] | None = None 
        self._desc_cache = None 
        self._review_cache = None 
        self._desc_index = None 
        self._review_align = None   

    def _build_name_to_appid(self) -> None:
        if self._name_to_appid is not None:
            return

        self._name_to_appid = {}
        appids, names, _, _ = self._build_desc_cache()
        for name, appid in zip(names, appids.tolist()):
            if not name:
                continue
            key = name.strip().lower()
            # On name collisions, keep the first one seen
            self._name_to_appid.setdefault(key, int(appid))
            

    def _build_desc_cache(self):
        if self._desc_cache is not None:
            return self._desc_cache
        
        if DESC_CACHE_PATH.exists():
            with open(DESC_CACHE_PATH, "rb") as f:
                self._desc_cache = pickle.load(f)
            return self._desc_cache
        
        df_description = _read_parquet(
            DF_DESCRIPTION_PATH, columns=["appid", "name"]
        )
        df_description_embedding = _read_parquet(
            DF_DESCRIPTION_EMBEDDING_PATH, columns=["appid", "embedding"]
        )

        df_review = _read_parquet(DF_REVIEW_PATH, columns=["appid", "review_score", "review_10"])
        df_review = df_review[df_review["review_10"].notna()].reset_index(drop=True)
        df_review_score = (
            df_review[["appid", "review_score"]]
            .drop_duplicates(subset=["appid"])
            .reset_index(drop=True)
        )

        desc_merged = (
            df_description
            .merge(df_description_embedding, on="appid", how="inner")
            .merge(df_review_score, on="appid", how="inner")
        )
        # Qdrant keyed description points by id=appid, so duplicates collapsed on upsert
        desc_merged = (
            desc_merged
            .drop_duplicates(subset=["appid"], keep="last")
            .sort_values("appid", kind="stable")
            .reset_index(drop=True)
        )
        if desc_merged.empty:
            raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                                detail="No description rows survived the parquet merge.")

        desc_vector_size = _vector_size(desc_merged["embedding"])
        M = np.empty((len(desc_merged), desc_vector_size), dtype=np.float32)
        _fill_f32(desc_merged["embedding"], M)

        self._desc_cache = (
            desc_merged["appid"].to_numpy(dtype=np.int64),
            desc_merged["name"].astype(str).tolist(),
            desc_merged["review_score"].to_numpy(dtype=np.int64),
            M
        )

        _dump_cache(DESC_CACHE_PATH, self._desc_cache)

        return self._desc_cache
    
    def _build_review_cache(self):
        if self._review_cache is not None:
            return self._review_cache
                
        if REVIEW_CACHE_PATH.exists():
            with open(REVIEW_CACHE_PATH, "rb") as f:
                self._review_cache = pickle.load(f)
            return self._review_cache
        
        df_review = _read_parquet(DF_REVIEW_PATH, columns=["appid"] + REVIEW_COLS)
        text_mask = np.ones(len(df_review), dtype=bool)
        for col in REVIEW_COLS:
            text_mask &= df_review[col].notna().to_numpy()
        valid_appids = (
            df_review.loc[text_mask, ["appid"]]
            .drop_duplicates(subset=["appid"])
            .reset_index(drop=True)
        )
        del df_review

        df_review_embedding = _read_parquet(
            DF_REVIEW_EMBEDDING_PATH, columns=["appid"] + EMBEDDING_COLS
        )
        emb_mask = np.ones(len(df_review_embedding), dtype=bool)
        for col in EMBEDDING_COLS:
            emb_mask &= df_review_embedding[col].notna().to_numpy()

        review_merged = (
            df_review_embedding[emb_mask]
            .merge(valid_appids, on="appid", how="inner")
            .drop_duplicates(subset=["appid"], keep="last")
            .sort_values("appid", kind="stable")
            .reset_index(drop=True)
        )
        del df_review_embedding
        if review_merged.empty:
            raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                                detail="No review rows survived the parquet merge.")

        reviews_per_game = REVIEWS_PER_GAME
        appids = review_merged["appid"].to_numpy(dtype=np.int64)
        vector_size = _vector_size(review_merged[EMBEDDING_COLS[0]])

        # preallocate and fill slot-by-slot, releasing each source column as we go
        review_tensor = np.empty((len(appids), reviews_per_game, vector_size), dtype=np.float32)
        for slot, col in enumerate(EMBEDDING_COLS):
            _fill_f32(review_merged[col], review_tensor[:, slot, :])
            del review_merged[col]

        mean_unit = review_tensor.mean(axis=1)
        centroid_norm = np.linalg.norm(mean_unit, axis=1)

        self._review_cache = (review_tensor, appids, mean_unit, centroid_norm)
        _dump_cache(REVIEW_CACHE_PATH, self._review_cache)

        return self._review_cache

    def _build_desc_index(self) -> dict[int, int]:
        if self._desc_index is None:
            appids, _, _, _ = self._build_desc_cache()
            self._desc_index = {int(a): i for i, a in enumerate(appids.tolist())}
        return self._desc_index

    def _build_review_align(self):
        """desc-row -> review-row mapping; identical for every query, so build once."""
        if self._review_align is None:
            desc_appid, _, _, _ = self._build_desc_cache()
            _, review_appid, _, _ = self._build_review_cache()
            pos = np.searchsorted(review_appid, desc_appid)
            pos_clipped = np.clip(pos, 0, len(review_appid) - 1)
            valid = review_appid[pos_clipped] == desc_appid
            self._review_align = (valid, pos_clipped[valid])
        return self._review_align

    def get_appid(self, id) -> int:
        if isinstance(id, (int, np.integer)):
            return id
        if isinstance(id, str):
            s = id.strip().strip('\'')
            if s.isdigit():
                return int(s)
            self._build_name_to_appid()
            appid = self._name_to_appid.get(s.lower())
            if appid is None:
                raise HTTPException(status_code = status.HTTP_400_BAD_REQUEST,
                                    detail = f"No game found with name: {id!r}")
            return int(appid)
        raise HTTPException(status_code = status.HTTP_400_BAD_REQUEST,
                            detail = f"identifier must be int or str, got {type(id)!r}")

    def get_point(self, appid: int) -> ScoredPoint:
        appids, names, review_score, M = self._build_desc_cache()
        idx = self._build_desc_index().get(int(appid))
        if idx is None:
            raise HTTPException(status_code = status.HTTP_400_BAD_REQUEST,
                                detail=f"No point found with appid {appid}")
        return ScoredPoint(
            id=int(appids[idx]),
            score=1.0,
            payload={
                "appid": int(appids[idx]),
                "name": names[idx],
                "review_score": int(review_score[idx]),
            },
            vector=M[idx],
        )
        
    def description_similarity(self, query_point: ScoredPoint, n: int) -> list[ScoredPoint]:
        """cosine similarity of description embeddings"""
        appids, names, review_score, M = self._build_desc_cache()
        
        q = np.asarray(query_point.vector, dtype=np.float32)
        scores = M @ q

        k = min(n + 1, scores.shape[0])
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]

        hits = []
        for i in top:
            appid = int(appids[i])
            if appid == int(query_point.id):
                continue
            hits.append(ScoredPoint(
                id=appid,
                score=float(scores[i]),
                payload={
                    "appid": appid,
                    "name": names[i],
                    "review_score": int(review_score[i]),
                },
            ))
        return hits[:n]

    def review_similarity(self, query_appid, method = 0):
        tensor, appid, mean_unit, centroid_norm = self._build_review_cache()
    
        query_index = np.searchsorted(appid, query_appid)
        if query_index >= len(appid) or query_index < 0 or appid[query_index] != query_appid:
            raise HTTPException(status_code = status.HTTP_400_BAD_REQUEST,
                                detail=f"No reviews cached for appid {query_appid}")
        
        scores = None 
        #centroid
        if method == 0:
            q_centroid = mean_unit[query_index]
            q_centroid_norm = centroid_norm[query_index]
            scores = (mean_unit @ q_centroid) / (centroid_norm * q_centroid_norm + ZERO_GUARD)
        
        #pairwise
        elif method == 1:
            q = tensor[query_index]
            cos = tensor @ q.T 
            scores = cos.mean(axis=(1,2))
            
        #best match           
        elif method == 2:
            q = tensor[query_index]
            cos = tensor @ q.T 
            row_max_sum = cos.max(axis=2).sum(axis=1)
            col_max_sum = cos.max(axis=1).sum(axis=1)
            scores = (row_max_sum + col_max_sum)/(2.0 * REVIEWS_PER_GAME)
             
        else:
            raise HTTPException(status_code = status.HTTP_400_BAD_REQUEST,
                                detail=f"Method option {method} not exist")

        scores[query_index] = 0.0
        return appid, scores
        
    # OLD CODE FOR MATHMATICAL REFERENCE; NOT USED
    # @staticmethod
    # def review_centroid_similarity(va: np.ndarray, vb: np.ndarray) -> float:
    #     """
    #     Using Cos(mean_i a_i, mean_j b_j)
    #     Return cosine similarity of the two games' review centroids.
    #     """
    #     if len(va) == 0 or len(vb) == 0:
    #         return 0.0
    #     return _cosine(va.mean(axis=0), vb.mean(axis=0))

    # @staticmethod
    # def review_pairwise_similarity(va: np.ndarray, vb: np.ndarray) -> float | None:
    #     """
    #     Using (1 / (n_a * n_b)) * sum_i sum_j cos(a_i, b_j)
    #     Mean of the full pairwise cosine matrix.
    #     """
    #     if len(va) == 0 or len(vb) == 0:
    #         return 0.0
    #     cos = _pairwise_cosine(va, vb)
    #     return float(cos.mean())

    # @staticmethod
    # def review_mutual_best_match_similarity(va: np.ndarray, vb: np.ndarray) -> float:
    #     """
    #     Using
    #         (1 / (n_a + n_b)) * 
    #         (sum_i max_j cos(a_i, b_j) + sum_j max_i cos(a_i, b_j))
    #     Match review to a best match against other game's reivews;
    #     Return mean over all reviews of both games.
    #     """
    #     if len(va) == 0 or len(vb) == 0:
    #         return 0.0
    #     cos = _pairwise_cosine(va, vb)         
    #     row_max_sum = cos.max(axis=1).sum()            # sum_i max_j
    #     col_max_sum = cos.max(axis=0).sum()            # sum_j max_i
    #     return float((row_max_sum + col_max_sum) / (len(va) + len(vb)))
    
    def _all_description_scores(self, query_vec: np.ndarray) -> tuple[list, list, list, list]:        
        appids, names, review_scores, vectors = self._build_desc_cache()
        
        M = np.asarray(vectors, dtype=np.float32)
        desc_scores = (M @ query_vec)
        return appids, names, review_scores, desc_scores
        
    def find_similar(self, id, n: int = 10, alpha: float = 0.5, method: int = 0) -> list[dict]:
        """
        Return the top n games most similar to id.

        Args:
            id: Game appid (int / numeric str) or game name (any case).
            n: Number of results to return.
            alpha: Weight of description vs review. Alpha inbetween 0 and 1.0 for similiarity score using game description and reiview; 1.0 for description only.
            method: indicates which review similiarity metrics to use  
                0 - centroid
                1 - pairwise sum
                2 - pairwise best match
            
        Returns:
            List of dicts: {"appid", "name", "review_score", "score"}
        """

        appid = self.get_appid(id)
        query_point = self.get_point(appid)
        if alpha >= 1.0:
            hits = self.description_similarity(query_point, n)
            return [
                {
                    "appid": h.payload.get("appid"),
                    "name": h.payload.get("name"),
                    "review_score": h.payload.get("review_score"),
                    "score": float(h.score) if h.score is not None else None,
                }
                for h in hits
            ]
            
        query_vec = np.asarray(query_point.vector, dtype=np.float32)
        desc_appid, name, review_scores, desc_sim = self._all_description_scores(query_vec)
        review_appid, review_sim = self.review_similarity(appid, method)
        
        desc_appid = np.asarray(desc_appid, dtype=np.int64)
        review_scores = np.asarray(review_scores, dtype=np.int64)
        desc_sim = np.asarray(desc_sim, dtype=np.float32)
        
        review_lookup = dict(zip(review_appid.tolist(), review_sim.tolist()))
        review_sim = np.array(
            [review_lookup.get(i, 0.0) for i in desc_appid.tolist()], dtype=np.float32
        )
        
        combined = alpha * desc_sim + (1-alpha) * review_sim
        
        order = np.argsort(-combined)
        results = []
        for i in order:
            aid = int(desc_appid[i])
            if aid == appid:
                continue
            results.append({
                "appid": aid,
                "name": name[i],
                "review_score": int(review_scores[i]),
                "score": float(combined[i]),
            })
            if len(results) >= n:
                break

        return results
        

if __name__ == "__main__":
    rec = GameRecommender()
    
    print("=== Query by name: 'portal 2' ===")
    for r in rec.find_similar("portal 2", n=5, alpha=0.5):
        print(r)
    print()
    
    print("=== Query by appid for dark souls: 570940 ===")
    for r in rec.find_similar(570940, n=5, alpha=0.5):
        print(r)
    print()

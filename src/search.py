import pickle
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.bm25 import bm25_search, build_index
from src.dense import dense_search
from src.fusion import fusion
from src.rerank import rerank
from src.paths import DATA, MODELS


class SearchEngine:

    def __init__(self):
        self.docs = pd.read_parquet(DATA / "corpus.parquet")
        self.index = build_index(self.docs)
        self.doc_ids = self.docs["_id"].tolist()
        self.doc_lengths = dict(zip(self.doc_ids, self.docs["tokens"].apply(len)))
        self.avgdl = sum(self.doc_lengths.values()) / len(self.docs) if len(self.docs) else 0
        self.corpus = dict(zip(self.doc_ids, self.docs["all"]))
        self.doc_embeddings = np.load(DATA / "doc_embeddings.npy")
        self.centroids = np.load(DATA / "centroids.npy")
        with open(DATA / "invlists.pkl", "rb") as f:
            self.invlists = pickle.load(f)
        self.dense_model = SentenceTransformer(str(MODELS / "dense"), local_files_only=True)
        self.cross_encoder = CrossEncoder(
            str(MODELS / "cross_encoder"),
            activation_fn=torch.nn.Sigmoid(),
            local_files_only=True,
        )

    def search(self, query, config={"use_dbm25": True, "use_dense": True, "use_rerank": True}):
        if not query.strip():
            return []

        if not config["use_dbm25"] and not config["use_dense"]:
            raise ValueError("Нельзя так")

        if config["use_dbm25"]:
            bm25_tops = bm25_search(
                self.docs, query, 100, self.index,
                doc_lengths=self.doc_lengths, avgdl=self.avgdl,
            )
            
        if config["use_dense"]:
            dense_tops, _ = dense_search(
                self.dense_model, self.doc_embeddings, self.centroids,
                self.doc_ids, self.invlists, query,
            )
        
        queries = {"user_query": query}

        if config["use_dbm25"] and config["use_dense"]:
            tops = fusion(queries, {"user_query": bm25_tops}, {"user_query": dense_tops})
        elif config["use_dbm25"]:
            tops = {"user_query": bm25_tops}
        else:
            tops = {"user_query": dense_tops}
        
        
        if config["use_rerank"]:
            return rerank(self.cross_encoder, tops, queries, self.corpus, k=10)["user_query"]
        else:
            return tops["user_query"]


@lru_cache(maxsize=1)
def get_search_engine():
    return SearchEngine()


def search(query, config):
    if not query.strip():
        return []
    return get_search_engine().search(query, config)

def return_docs(query, config={"use_dbm25": True, "use_dense": True, "use_rerank": True}):
    if not query.strip():
        return {}

    engine = get_search_engine()
    results = engine.search(query, config)
    docs = engine.docs.set_index("_id")
    return {
        doc_id: (docs.at[doc_id, "title"], docs.at[doc_id, "text"])
        for doc_id, _ in results
    }

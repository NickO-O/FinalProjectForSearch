import pandas as pd
from src.bm25 import tokenize, build_index
from sklearn.cluster import KMeans
from src.ivf import ivf_assign
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer
import pickle
import torch
import json
import os
from src.paths import DATA, MODELS

SEED = 20260605

def init():
    # загружаем данные, если не загружены, если нет стат переменных тоже их строим
    DATA.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    files = os.listdir(DATA)

    if "corpus.parquet" not in files:
        print("Скачивание корпуса документов")
        corpus = pd.read_parquet("hf://datasets/BeIR/scidocs/corpus/corpus-00000-of-00001.parquet")
        corpus["tokens"] = (
            corpus["title"].fillna("") + " " + corpus["text"].fillna("")
        ).apply(tokenize)

        corpus["all"] = (
            corpus["title"].fillna("") + " " + corpus["text"].fillna("")
        )
        corpus.to_parquet(DATA / "corpus.parquet", index=False, compression="snappy")

    if "queries.parquet" not in files:
        print("Скачивание запросов")
        queries = pd.read_parquet("hf://datasets/BeIR/scidocs/queries/queries-00000-of-00001.parquet")
        queries.to_parquet(DATA / "queries.parquet", index=False, compression="snappy")


    if "cross_encoder" not in os.listdir(MODELS):
        cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2", activation_fn=torch.nn.Sigmoid())
        cross_encoder.save_pretrained(str(MODELS / "cross_encoder"))

    
    if "dense" not in os.listdir(MODELS):
        dense_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        dense_model.save_pretrained(str(MODELS / "dense"))

    if "doc_embeddings.npy" not in files:
        corpus = pd.read_parquet(DATA / "corpus.parquet")
        dense_model = SentenceTransformer(str(MODELS / "dense"), local_files_only=True)
        print("Вычисление эмбеддингов документов")

        doc_embeddings = dense_model.encode(
            list(corpus["all"]),
            batch_size=64,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        np.save(DATA / "doc_embeddings.npy", doc_embeddings)

    if "centroids.npy" not in files or "invlists.pkl" not in files:
        if "doc_embeddings.npy" in files:
            doc_embeddings = np.load(DATA / "doc_embeddings.npy")
        print("Построение IVF-индекса")

        N, d = doc_embeddings.shape
        nlist = int(np.sqrt(N))

        kmeans = KMeans(
            n_clusters=nlist,
            random_state=SEED,
            n_init=10
        )

        kmeans.fit(doc_embeddings)

        centroids = kmeans.cluster_centers_.astype("float32")
        invlists = ivf_assign(doc_embeddings, centroids)

        np.save(DATA / "centroids.npy", centroids)

        with open(DATA / "invlists.pkl", "wb") as f:
            pickle.dump(invlists, f)

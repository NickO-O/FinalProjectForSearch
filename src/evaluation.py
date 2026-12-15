import pandas as pd

from src.metrics import nDCG, MAP, MRR
from src.paths import DATA


QRELS_URL = "https://huggingface.co/datasets/BeIR/scidocs-qrels/resolve/main/test.tsv"


def load_qrels():
    path = DATA / "qrels.parquet"
    if path.exists():
        return pd.read_parquet(path)
    qrels = pd.read_csv(QRELS_URL, sep="\t", dtype={"query-id": str, "corpus-id": str})
    DATA.mkdir(parents=True, exist_ok=True)
    qrels.to_parquet(path, index=False)
    return qrels


def evaluate_search(config, sample_size=30, seed=20260605, search_fn=None, progress=print):
    if sample_size <= 0:
        raise ValueError("Количество запросов должно быть положительным")
    queries = pd.read_parquet(DATA / "queries.parquet").copy()
    qrels = load_qrels().copy()
    queries["_id"] = queries["_id"].astype(str)
    qrels["query-id"] = qrels["query-id"].astype(str)
    qrels["corpus-id"] = qrels["corpus-id"].astype(str)
    eligible = queries[queries["_id"].isin(qrels["query-id"])].drop_duplicates("_id")
    if eligible.empty:
        raise ValueError("Нет запросов с разметкой релевантности")
    sample = eligible.sample(n=min(sample_size, len(eligible)), random_state=seed)
    relevance = {
        qid: group.groupby("corpus-id")["score"].max().to_dict()
        for qid, group in qrels.groupby("query-id")
    }
    if search_fn is None:
        from src.search import search
        search_fn = search

    rankings, rels = [], []
    for number, (qid, query) in enumerate(
        sample[["_id", "text"]].itertuples(index=False, name=None), start=1
    ):
        results = search_fn(query, config)
        rankings.append(list(dict.fromkeys(str(did) for did, _ in results)))
        rels.append(relevance[qid])
        if progress is not None:
            progress(f"Проверено запросов: {number}/{len(sample)}")

    return {
        "nDCG@10": nDCG(rankings, rels),
        "MAP": MAP(rankings, rels),
        "MRR": MRR(rankings, rels),
        "num_queries": len(sample),
        "seed": seed,
        "max_returned": max(map(len, rankings)),
    }

import numpy as np
from sklearn.cluster import KMeans
SEED = 20260605

def exact_topk(q, X, k): # поскольку вектора все равно единичные
    distances = np.sum((X - q) ** 2, axis=1)
    return np.lexsort((np.arange(len(X)), distances))[:k]


def rerank_exact(cands, q, X, k):
    cands = np.asarray(cands, dtype=int)

    distances = np.sum((X[cands] - q) ** 2, axis=1)

    order = np.lexsort((cands, distances))[:k]

    return cands[order]

def ivf_assign(X, centroids):
    distances = (
        np.sum(X ** 2, axis=1)[:, None]
        + np.sum(centroids ** 2, axis=1)[None, :]
        - 2 * X @ centroids.T
    )

    labels = distances.argmin(axis=1)

    return [
        np.where(labels == i)[0]
        for i in range(len(centroids))
    ]

def ivf_search(q, X, centroids, invlists, nprobe, k):
    nearest = exact_topk(q, centroids, nprobe)

    candidates = np.concatenate([
        invlists[i] for i in nearest
    ])

    top = rerank_exact(candidates, q, X, k)
    
    return top, len(candidates) / len(X)


# def ivf(doc_embeddings, qst_embeddings):
#     N, d = doc_embeddings.shape
#     Q = qst_embeddings.shape[0]    

#     nlist = int(np.sqrt(N))
#     kmeans = KMeans(n_clusters=nlist, random_state=SEED, n_init=10)
#     kmeans.fit(doc_embeddings)
#     centroids = kmeans.cluster_centers_.astype("float32")
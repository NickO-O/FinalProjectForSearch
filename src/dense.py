from src.ivf import ivf_search 

def dense_search(dense_model, doc_embeddings, centroids, doc_ids, invlists, query, k=100, nprobe=8):

    query_emb = dense_model.encode(
        query,
        normalize_embeddings=True,
        convert_to_numpy=True
    )
    
    indices, scanned_ratio = ivf_search(
        q=query_emb,
        X=doc_embeddings,
        centroids=centroids,
        invlists=invlists,
        nprobe=nprobe,
        k=k
    )

   

    scores = doc_embeddings[indices] @ query_emb

    ranked = [
        (doc_ids[idx], float(score))
        for idx, score in zip(indices, scores)
    ]

    return ranked, scanned_ratio
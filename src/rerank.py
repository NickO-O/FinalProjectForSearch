def rerank(cross_encoder, first_stage, queries_dict, corpus, k=100):

    tops = {}

    for qid, docs in first_stage.items():
        query = queries_dict[qid]

        doc_ids = [doc_id for doc_id, score in docs[:k]]

        pairs = [
            (query, corpus[did])
            for did in doc_ids
        ]

        if not pairs:
            tops[qid] = []
            continue

        scores = cross_encoder.predict(
            pairs,
            batch_size=32,
            show_progress_bar=False
        )

        reranked = sorted(
            zip(doc_ids, scores),
            key=lambda x: x[1],
            reverse=True
        )

        tops[qid] = reranked[:k]

    return tops
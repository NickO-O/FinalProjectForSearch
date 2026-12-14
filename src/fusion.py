from collections import defaultdict


def rrf_fusion(rankings, rrf_k=60, top_k=100):
    scores = defaultdict(float)
    for ranked_docs in rankings:
        for rank, (did, score) in enumerate(ranked_docs, start=1):
            # print(rank, rrf_k)
            scores[did] += 1 / (rrf_k + rank)

    ranked = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return ranked[:top_k]


def fusion(queries_dict, first_tops, second_tops):
    rrf_merge = dict()
    for qid in queries_dict:
        if qid in first_tops and qid in second_tops:
            rrf_merge[qid] = rrf_fusion([first_tops[qid], second_tops[qid]])
    return rrf_merge
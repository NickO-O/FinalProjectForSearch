from math import log2

def dcg_at_k(ranking, rels, k=10): # сначала dcg
    summ = 0
    for i, doc_id in enumerate(ranking[:k]):
        summ += (2 ** rels.get(doc_id, 0) - 1) / log2(i + 2)

    return summ

def ndcg_at_k(ranking, rels, k=10):
    
    best_ranking = sorted(rels.keys(), key=lambda x: -rels.get(x, 0) )

    dcg = dcg_at_k(ranking, rels, k)
    idcg = dcg_at_k(best_ranking, rels, k)

    if idcg == 0:
        return 0.0
    return dcg / idcg

def nDCG(all_rankings, all_rels):
    summ = 0
    for ranking_id in range(len(all_rankings)):
        summ += ndcg_at_k(all_rankings[ranking_id], all_rels[ranking_id])

    if len(all_rankings) == 0:
        return 0
    return summ / len(all_rankings)


def AP(ranking, rels):
    total_relevant = sum(rel > 0 for rel in rels.values())
    if total_relevant == 0:
        return 0.0

    precision_sum = 0.0
    hits = 0
    for rank, doc_id in enumerate(ranking, start=1):
        if rels.get(doc_id, 0) > 0:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / total_relevant


def MAP(all_rankings, all_rels):
    if len(all_rankings) != len(all_rels):
        raise ValueError("Количество выдач и разметок должно совпадать")
    if len(all_rankings) == 0:
        return 0.0
    return sum(AP(ranking, rels)
               for ranking, rels in zip(all_rankings, all_rels)) / len(all_rankings)


def RR(ranking, rels):
    for i in range(len(ranking)):
        if rels.get(ranking[i], 0) > 0:
            return 1 / (i + 1)
    return 0

def MRR(all_rankings, all_rels):
    summ = 0
    for ranking_id in range(len(all_rankings)):
        summ += RR(all_rankings[ranking_id], all_rels[ranking_id])

    if len(all_rankings) == 0:
        return 0
    return summ / len(all_rankings)
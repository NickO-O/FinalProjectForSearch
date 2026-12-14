import string
import math 
from heapq import nlargest
from collections import defaultdict

# переменные для сохранения: index, tokens

def tokenize(text):
    text = text.lower()

    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()

    return tokens


def build_index(data):
    inverted_index = {}

    for doc_id, tokens in zip(data["_id"], data["tokens"]):
        for token in tokens:
            if token not in inverted_index:
                inverted_index[token] = dict()
            inverted_index[token][doc_id] = inverted_index[token].get(doc_id, 0) + 1
    return inverted_index


def bm25_search(docs, query, k, index, k1=1.5, b=0.75, tokenizer=tokenize,
                *, doc_lengths=None, avgdl=None):
    # index = build_index(docs)
    N = len(docs)
    if N == 0 or k <= 0:
        return []
    if doc_lengths is None:
        doc_lengths = dict(zip(docs["_id"], docs["tokens"].apply(len)))

    if avgdl is None:
        avgdl = sum(doc_lengths.values()) / N
    if avgdl == 0:
        return []
    query_tokens = tokenizer(query)
    scores = defaultdict(float)

    for term in query_tokens:

        if term not in index:
            continue

        df = len(index[term])
        idf = math.log((N - df + 0.5) / (df + 0.5) + 1)

        for doc_id, tf in index[term].items():
            dl = doc_lengths[doc_id]
            num = tf * (k1 + 1)
            den = (
                tf
                + k1 * (
                    1 - b
                    + b * dl / avgdl
                )
            )

            scores[doc_id] += idf * num / den

    return nlargest(k, scores.items(), key=lambda x: x[1])

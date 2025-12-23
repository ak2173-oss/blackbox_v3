import math
from typing import Any, Dict, List, Tuple


def tokenize(text: str) -> List[str]:
    return [token.lower() for token in text.split() if token.strip()]


def build_bm25(chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    corpus = [tokenize(chunk["text"]) for chunk in chunks]
    doc_count = len(corpus)
    avg_doc_len = sum(len(doc) for doc in corpus) / max(doc_count, 1)

    doc_freq: Dict[str, int] = {}
    for doc in corpus:
        for term in set(doc):
            doc_freq[term] = doc_freq.get(term, 0) + 1

    idf: Dict[str, float] = {}
    for term, freq in doc_freq.items():
        idf[term] = math.log(1 + (doc_count - freq + 0.5) / (freq + 0.5))

    return {
        "corpus": corpus,
        "idf": idf,
        "avg_doc_len": avg_doc_len,
        "k1": 1.5,
        "b": 0.75,
    }


def score_bm25(query: str, chunks: List[Dict[str, Any]], index: Dict[str, Any]) -> List[Tuple[float, Dict[str, Any]]]:
    tokens = tokenize(query)
    scores: List[Tuple[float, Dict[str, Any]]] = []
    for chunk, doc in zip(chunks, index["corpus"]):
        score = 0.0
        doc_len = len(doc)
        term_freq: Dict[str, int] = {}
        for term in doc:
            term_freq[term] = term_freq.get(term, 0) + 1
        for term in tokens:
            if term not in term_freq:
                continue
            tf = term_freq[term]
            idf = index["idf"].get(term, 0.0)
            denom = tf + index["k1"] * (1 - index["b"] + index["b"] * doc_len / index["avg_doc_len"])
            score += idf * (tf * (index["k1"] + 1) / denom)
        scores.append((score, chunk))
    scores.sort(key=lambda item: item[0], reverse=True)
    return scores

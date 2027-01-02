from fastembed.rerank.cross_encoder import TextCrossEncoder


# Load the model
def load_reranker() -> TextCrossEncoder:
    return TextCrossEncoder("Xenova/ms-marco-MiniLM-L-6-v2", cache_dir="evals/data/models")


# Reorder positions
def rerank(model: TextCrossEncoder, query: str, texts: list[str]) -> list[int]:
    scores = list(model.rerank(query, texts))
    reranked = sorted(range(len(texts)), key = lambda i: scores[i], reverse = True)

    points = {}
    for order in (range(len(texts)), reranked):
        for position, i in enumerate(order, start = 1):
            points[i] = points.get(i, 0) + 1 / (60 + position)
    
    return sorted(points, key = points.get, reverse = True)
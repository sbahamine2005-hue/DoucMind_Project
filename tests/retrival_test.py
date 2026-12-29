import json

from langchain_core.documents import Document

from chat import StanderRAG, my_model

K = 5


def load_file():
    with open("retrival_json.json", mode="r", encoding="utf-8") as file:
        return json.load(file)


def load_text(file_path):
    with open(file_path, mode="r", encoding="utf-8") as file:
        text = file.read()
    return [Document(page_content=text, metadata={"source": file_path, "page": 0})]


def find_rank(chunks, expected):
    """Position (1 = first) of the first chunk holding the expected words, or None."""
    for rank, chunk in enumerate(chunks, start=1):
        text = " ".join(chunk.page_content.split()).lower()
        if expected.lower() in text:
            return rank
    return None


def get_scores(ranks):
    total = len(ranks)
    found = [r for r in ranks if r is not None]
    return {
        "found": len(found),
        "missed": total - len(found),
        "first": sum(1 for r in found if r == 1),
        "mrr": sum(1 / r for r in found) / total,
    }


def print_summary(name, ranks):
    total = len(ranks)
    s = get_scores(ranks)
    print(f"\n{name}")
    print(f"  Found in top {K}:  {s['found']}/{total} ({s['found'] / total:.0%})")
    print(f"  Ranked first:    {s['first']}/{total} ({s['first'] / total:.0%})")
    print(f"  Missed:          {s['missed']}")
    print(f"  MRR:             {s['mrr']:.2f}")


# a separate store, so your other PDFs do not disturb the test
rag = StanderRAG(model=my_model, loading_function=load_text, store="test_rag_stor")
rag.fill("retrival_text.txt")

senarios = load_file()
similarity_ranks = []
mmr_ranks = []

for s in senarios:
    question = s["question"]
    expected = s["expected"]

    similarity = find_rank(rag.vector_stor.similarity_search(question, k=K), expected)
    mmr = find_rank(rag.retriever.invoke(question), expected)   

    similarity_ranks.append(similarity)
    mmr_ranks.append(mmr)
    print(f"{s['id']:>2}  similarity: {similarity or 'miss':<5} mmr: {mmr or 'miss':<5} {question}")

print("\n--------------- Summary ---------------")
print(f"Scenarios: {len(senarios)}")
print_summary("Similarity search", similarity_ranks)
print_summary("MMR (your retriever)", mmr_ranks)

difference = get_scores(mmr_ranks)["mrr"] - get_scores(similarity_ranks)["mrr"]
if abs(difference) < 0.005:
    print("\nVerdict: both methods rank about the same")
elif difference > 0:
    print("\nVerdict: MMR ranks better")
else:
    print("\nVerdict: similarity search ranks better")
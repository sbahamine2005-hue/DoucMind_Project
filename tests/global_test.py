import json
import re
import time
import unicodedata
import uuid

from chat import build_graph

PAUSE = 30  #this only to avoid hitting the rate limit 


def load_file():
    with open("global_senarios.json", mode="r", encoding="utf-8") as file:
        return json.load(file)


def clean(text):
    """Remove the formatting that could hide a correct word."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[*_\u2010-\u2015-]", " ", text)
    return " ".join(text.split())


def has_word(text, word):
    return re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text) is not None


def is_correct(answer, expected):
    """The answer needs at least one word from every group."""
    text = clean(answer)
    return all(any(has_word(text, word) for word in group) for group in expected)


def run_graph(graph, question):
    #a new thread id each time and like that one scenario cannot influence another
    config = {"configurable": {"thread_id": f"test_{uuid.uuid4()}"}}
    route, answer, score, retries = None, "", 0, 0
    start = time.perf_counter()

    for chunk in graph.stream({"question": question}, config, stream_mode="updates"):
        for node, update in chunk.items():
            if route is None and node == "rag_pipline_node":
                route = "rag"
            elif route is None and node == "model_node":
                route = "model"
            elif node == "validation_node":
                answer = update["best_response"]
                score = update["best_scor"]
            elif node == "rewrite_node":
                retries = update["n_retry"]

    return route, answer, score, retries, time.perf_counter() - start


def percent(part, total):
    return f"{part}/{total} ({part / total:.0%})" if total else "no result"


graph = build_graph()
senarios = load_file()
results = []
errors = 0

for s in senarios:
    try:
        route, answer, score, retries, seconds = run_graph(graph, s["question"])
    except Exception as e:
        errors += 1
        print(f"{s['id']:>2} ERROR ({type(e).__name__}: {e})")
    else:
        route_ok = route == s["route"]
        answer_ok = is_correct(answer, s["expected"])
        results.append({
            "id": s["id"], "question": s["question"], "expected_route": s["route"],
            "route": route, "route_ok": route_ok, "answer": answer, "answer_ok": answer_ok,
            "judge_score": round(score, 1), "retries": retries, "seconds": round(seconds, 1),
        })
        status = "PASS" if route_ok and answer_ok else "FAIL"
        print(f"{s['id']:>2} {status}  route: {route:<5} answer: {'ok' if answer_ok else 'wrong':<5} "
              f"score: {score:.1f}  retries: {retries}  {seconds:.1f}s")
    time.sleep(PAUSE)

with open("global_results.json", mode="w", encoding="utf-8") as file:
    json.dump(results, file, indent=2, ensure_ascii=False)

print("\n--------------- Summary ---------------")
print(f"Scenarios: {len(senarios)}   Errors: {errors}")
for name, route in [("RAG questions", "rag"), ("Model only questions", "model")]:
    group = [r for r in results if r["expected_route"] == route]
    print(f"\n{name}")
    print(f"  Right route:   {percent(sum(r['route_ok'] for r in group), len(group))}")
    print(f"  Right answer:  {percent(sum(r['answer_ok'] for r in group), len(group))}")

if results:
    total = len(results)
    print("\nOverall")
    print(f"  Passed:        {percent(sum(r['route_ok'] and r['answer_ok'] for r in results), total)}")
    print(f"  Judge score:   {sum(r['judge_score'] for r in results) / total:.1f} / 10")
    print(f"  Retries:       {sum(r['retries'] for r in results)}")
    print(f"  Average time:  {sum(r['seconds'] for r in results) / total:.1f} s")
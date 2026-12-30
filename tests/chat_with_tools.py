import json
import re
import time
import unicodedata
from pathlib import Path

from tools_chat import ask_with_tools


PAUSE = 20  


ENABLED = {"calc": True, "wiki": True, "web": True}
CONFIG = {"wiki": {"lang": "en"}, "web": {"results": 3}}


def load_file():
    with open("tests/chat_with_tools.json", mode="r", encoding="utf-8") as file:
        return json.load(file)


def split_response(response):
    """Separate the answer from the '*Tool used: ...*' line."""
    answer, _, footer = response.partition("*Tool used:")
    tools = [name.strip() for name in footer.strip(" *\n").split(",") if name.strip()]
    return answer, tools


def is_correct(answer, expected):
    text = unicodedata.normalize("NFKC", answer).lower().replace("{,}", "")
    text = re.sub(r"(?<=\d)[, ](?=\d{3}(?!\d))", "", text)   # 7,006,652 -> 7006652
    return all(word in text for word in expected)


senarios = load_file()
results = []
errors = 0

for s in senarios:
    question = s["question"]
    expected_tool = s["tool"]
    expected = s["expected"]

    try:
        response = ask_with_tools(question, ENABLED, CONFIG)
        answer, used = split_response(response)
    except Exception as e:
        errors += 1
        print(f"{s['id']:>2} ERROR ({type(e).__name__}: {e})")
    else:
        tool_ok = expected_tool in used
        answer_ok = is_correct(answer, expected)
        results.append({"tool": expected_tool, "tool_ok": tool_ok, "answer_ok": answer_ok})
        status = "PASS" if tool_ok and answer_ok else "FAIL"
        print(f"{s['id']:>2} {status}  used: {', '.join(used) or 'no tool':<15} "
              f"answer: {'ok' if answer_ok else 'wrong'}")
        if status == "FAIL":
            print(f"   {answer.strip()[:200]}")
    time.sleep(PAUSE)


def percent(part, total):
    return f"{part}/{total} ({part / total:.0%})" if total else "no result"


print("\n--------------- Summary ---------------")
print(f"Scenarios: {len(senarios)}   Errors: {errors}")
for tool in ["calculate", "wikipedia", "tavily_search"]:
    group = [r for r in results if r["tool"] == tool]
    print(f"\n{tool}")
    print(f"  Right tool:    {percent(sum(r['tool_ok'] for r in group), len(group))}")
    print(f"  Right answer:  {percent(sum(r['answer_ok'] for r in group), len(group))}")

print("\nOverall")
print(f"  Passed:        {percent(sum(r['tool_ok'] and r['answer_ok'] for r in results), len(results))}")
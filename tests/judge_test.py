import json
import time
from pathlib import Path

from chat import LlmjudgePipline

CRITERIA = ["correctness", "clarity", "precision"]
TOLERANCE = 1   # a score for evaluation 
PAUSE = 15   #since we have a 10 request per minute but a limited token i need this pose 

file = Path(__file__).with_name("judge_scenarios.json")
scenarios = json.loads(file.read_text(encoding="utf-8"))

correct = wrong = failed = 0

for s in scenarios:
    try:
        result = LlmjudgePipline.llm_judge(
            question=s["question"], answer=s["answer"], reference=s["reference"]
        )
        got = {c: result[c] for c in CRITERIA}
        ok = all(abs(got[c] - s["expected"][c]) <= TOLERANCE for c in CRITERIA)
    except Exception as e:
        failed += 1
        print(f"{s['id']:>2} {s['type']:<13} NO RESULT ({type(e).__name__}: {e})")
    else:
        correct += ok
        wrong += not ok
        print(f"{s['id']:>2} {s['type']:<13} {'OK' if ok else 'WRONG':<6}"
              f" expected {list(s['expected'].values())}  got {list(got.values())}")
    time.sleep(PAUSE)

judged = correct + wrong
print("\n----- Summary -----")
print(f"Scenarios:        {len(scenarios)}")
print(f"Judged correctly: {correct}")
print(f"Judged wrongly:   {wrong}")
print(f"No result:        {failed}")
if judged:
    print(f"Accuracy:         {correct / judged:.0%} of {judged} judged")
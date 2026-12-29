from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from dotenv import load_dotenv
from langchain_groq import ChatGroq
import os
import time 
import json 



load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

my_model = ChatGroq(model= "openai/gpt-oss-120b",
                 temperature= 0.5,
                 max_tokens= 1000
                 )


CHECKS = ["keeps_intent", "fixes_critique", "stands_alone", "no_invention"]
PAUSE = 15

judge_prompt = PromptTemplate.from_template("""You check a rewritten question. Be strict.

Original question: {question}
Critique of the failed answer: {critique}
Expected intent: {expected_intent}
Rewritten question: {new_question}

Answer each check with true or false:
- keeps_intent: it asks for what the expected intent describes
- fixes_critique: it solves the problem named in the critique
- stands_alone: it is clear without any other context
- no_invention: it adds no details absent from the question and critique, and does not answer the question

Respond ONLY with JSON:
{{"keeps_intent": <bool>, "fixes_critique": <bool>, "stands_alone": <bool>, "no_invention": <bool>}}""")


reformulation_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a query reformulator.
    Given the original query, the previous failed answer, and the critique explaining why it failed,
    rewrite the query to be clearer and more specific so the agent can answer it correctly.
    Respond ONLY with the reformulated query as plain text."""),
    ("human", "Original Query: {query}\nPrevious Answer: {previous_answer}\nCritique: {critique}")

])

judge_chain = judge_prompt | my_model | JsonOutputParser()


reformulation_chain = reformulation_prompt | my_model | StrOutputParser()


def load_file():
    with open("rewrite_json.json", mode="r", encoding="utf-8") as file:
        return json.load(file) 


def rewrite_node(question, answer, critique):
    new_question = reformulation_chain.invoke({"query":question,
                                               "previous_answer":answer,
                                               "critique":critique})
    return new_question

#now passing to test

senarios = load_file() 

passed = failed = no_result = 0

for s in senarios:
    question = s["question"]
    answer = s["answer"]
    critique = s["critique"]
    expected_intent = s["expected_intent"]

    try:
        new_question = rewrite_node(question, answer, critique)

        if not new_question:
            raise ValueError("the rewriter returned nothing")
        result = judge_chain.invoke(
            {"question": question, "critique": critique,
             "expected_intent": expected_intent, "new_question": new_question}
        )

        bad = [c for c in CHECKS if result[c] is not True]#"keeps_intent"
    except Exception as e:
        no_result += 1
        print(f"\n{s['id']:>2} NO RESULT ({type(e).__name__}: {e})")
    else:
        passed += not bad
        failed += bool(bad)
        print(f"\n{s['id']:>2} {'PASS' if not bad else 'FAIL: ' + ', '.join(bad)}")
        print(f"   before: {question}")
        print(f"   after:  {new_question}")
    time.sleep(PAUSE)    

judged = passed + failed
print("\n--------------- Summary ---------------")
print(f"Scenarios:  {len(senarios)}")
print(f"Passed:     {passed}")
print(f"Failed:     {failed}")
print(f"No result:  {no_result}")
if judged:
    print(f"Pass rate:  {passed / judged:.0%} of {judged} judged")
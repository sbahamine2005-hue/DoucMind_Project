from dotenv import load_dotenv
import os
import time 
from typing import List,Annotated, Literal, TypedDict
from pathlib import Path
import hashlib
import json
import uuid

from langchain_groq import ChatGroq
from groq import RateLimitError, APIConnectionError
import pypdf
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpointEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.indexing import index
from langchain_classic.indexes import SQLRecordManager
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser

from langsmith import traceable, get_current_run_tree
from langsmith import Client

from langgraph.graph import START , END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool




#let's start by loading all envirement varible 
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
HUGGINGFACEHUB_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")
#for the postersql database
DB_URL = os.getenv("DATABASE_URL")



my_model = ChatGroq(model= "openai/gpt-oss-120b",
                 temperature= 0.5,
                 max_tokens= 1000
                 )



""" This class to track the user usage per munite/day/month """
"""RPM: Requests per minute
RPD: Requests per day
TPM: Tokens per minute
TPD: Tokens per day"""

###############################################################################
##################################### RAG #####################################
# Uploading the pdf file 
def load_pdf_pages(file_path)-> List[Document]:
    reader = pypdf.PdfReader(file_path)
    file_name = Path(file_path).name
    return [
        Document(
            page_content= page.extract_text() or "",
            metadata ={"source":file_name, "page":i}
        )
        for i, page in enumerate(reader.pages)
    ]



docs = load_pdf_pages(r"C:\Users\Electro\Desktop\Black_Cat.pdf")


# the RAG class pipline 
class StanderRAG():
    def __init__(self, model, loading_function, store: str= "my_rag_stor"):
        self.model = model
        self.prompt = PromptTemplate.from_template(
            '''
You are a helpful assistant. Answer the question using only the context below.
If the context does not contain the answer, say "I could not find this in the
provided document." Do not use outside knowledge. Keep the answer concise.

Context:
{context}

Question: {question}

Answer:''' 
        )

        self.chain = self.prompt | self.model

        self.loading_from_pdf = loading_function

        self.spliter = RecursiveCharacterTextSplitter(
                            chunk_size = 1_200, chunk_overlap=120, add_start_index = True
                        )

        self.embeddings = HuggingFaceEmbeddings(
                        model_name= "BAAI/bge-base-en-v1.5",
                        encode_kwargs={"normalize_embeddings": True},    
                    )

        self.store = Path(f"./{store}")
        self.store.mkdir(exist_ok= True)

        self.vector_stor =Chroma(
                            collection_name = "amine_vector_stor",
                            embedding_function = self.embeddings,
                            persist_directory= str(self.store /"chroma"),
                            collection_metadata={"hnsw:space": "cosine"}
                            ) 
        self.retriever = self.vector_stor.as_retriever(
                        search_type= "mmr",
                        search_kwargs= {"k":5, "fetch_k":20, "lambda_mult": 0.5}
                    )

    #we fill our vecot stor data base
    def fill(self, file_path):
        self.docs = self.loading_from_pdf(file_path= file_path)
        self.all_chunks = self.spliter.split_documents(self.docs)
    
        #the recorde managers
        self.recorde_manager = SQLRecordManager(
            "chroma/amine_vector_stor",
            db_url= f"sqlite:///{self.store /'recorde_manager'}"
        )
        self.recorde_manager.create_schema()

        self.resulte = index(
            docs_source= self.all_chunks,
            vector_store= self.vector_stor,
            record_manager= self.recorde_manager,
            batch_size= 100,
            cleanup= 'incremental',
            source_id_key= "source",
            key_encoder= 'sha256'
        )

        
        return self.resulte
        
    def retrive(self, question):
        self.retrived_document = self.retriever.invoke(question)
        context_list = [
                        f"""[source: {doc.metadata['source']}, page: {doc.metadata['page'] + 1}] 
{doc.page_content}""" for doc in self.retrived_document]

        our_context ="\n---\n\n".join(context_list)
        result = self.vector_stor.similarity_search_with_relevance_scores(query= question, k= 5)
        return our_context , result
        
        
    def answer(self, question, context):
        "documment should be a list of retrived documment"
        self.final_answer = self.chain.invoke({"context": context, "question": question})
        return self.final_answer




#llm as judge , 
class LLMJudge():
    def __init__(self,model):
        self.model = model

        self.prompt =PromptTemplate.from_template("""You are an impartial evaluator. Judge the quality of the ANSWER to the QUESTION.

Evaluate on three criteria, each scored from 1 to 5:

1. Correctness: Is the answer factually accurate and does it actually address the question?
   1 = mostly wrong or off-topic, 3 = partly correct with notable errors or gaps, 5 = fully correct.
2. Clarity: Is it well organized and easy to understand?
   1 = confusing, 3 = understandable but messy or wordy, 5 = clear and well structured.
3. Precision: Is it specific and concise, with no vague filler or irrelevant content?
   1 = vague or padded, 3 = somewhat specific, 5 = exact and to the point.

Rules:
- Be strict. Reserve 5 for answers with no meaningful flaws.
- Do not reward length. A short correct answer beats a long padded one.
- If the answer contains a factual error, correctness cannot exceed 2.
- Base your judgment only on the question, the answer, and the reference (if given).

Question:
{question}

Reference answer (may be empty):
{reference}

Answer to evaluate:
{answer}

First write a brief justification (2-3 sentences) for each criterion.
Then output the final result as JSON on the last line, exactly in this format:
{{"correctness": <int>, "clarity": <int>, "precision": <int>, "critique": "<what is wrong or missing>"}}
""")


        self.chain = self.prompt|self.model

    def llm_judge(self, question, answer, reference):
        answer = self.chain.invoke({"question": question,"reference": reference , "answer": answer})  
        
        try:
            text = answer.content
            if not text or not text.strip():
                return None#now we handle the Non,"" and " " and Noen resulet
            
            last_line = text.strip().splitlines()[-1]
            json_last_line = json.loads(last_line)

        except json.JSONDecodeError as e:
            print(f"the resulte was not a Json format") 
            return None   
        return json_last_line



def llm_response(message):
    response = my_model.invoke(message)
    response = response.content
    
    return response
def agent_tracking(project_name: str= "my_nlp_project"):
    client = Client()
    stats = client.get_run_stats(project_names=[project_name])
    keys = [
        "prompt_tokens", "completion_tokens", "total_tokens", "total_cost",
        "prompt_tokens_p50", "prompt_tokens_p99",
        "completion_tokens_p50", "completion_tokens_p99",
    ]
    return {key: stats.get(key) for key in keys}  



RAGPipline = StanderRAG(model= my_model, loading_function=load_pdf_pages)
LlmjudgePipline = LLMJudge(model= my_model)
#Now the graph Parte 
class State(TypedDict):
    messages: Annotated[list, add_messages]
    rewrited_question: str
    question: str
    response : str
    best_response: str
    context : str
    top_rlevence_score : list
    path_decsion_threchhold : float
    scor: float
    best_scor: float
    critique: str
    n_retry: int


history_prompt = ChatPromptTemplate.from_messages([
    ("system", """You rewrite the user's latest question so it can be understood without the conversation.
Use the conversation only to resolve references such as "the second one" or "that rule".
If the question is already clear on its own, return it unchanged.
Keep the user's language. Never answer the question and never add information that is not in the conversation.
Respond ONLY with the question as plain text."""),
    ("human", "Conversation:\n{history}\n\nLatest question: {question}")
])

history_chain = history_prompt | my_model | StrOutputParser()

def prepare_node(state: State):
    question = state["question"].strip()
    history_messages = state.get("messages", [])[-6:]
    rewrited_question = question

    if history_messages:  # skipped on the first message of a thread
        history = "\n".join(f"{m.type}: {m.content}" for m in history_messages)
        rewrited_question = history_chain.invoke(
            {"history": history, "question": question}
        ).strip() or question

    # reset every per-turn field, because the checkpointer keeps the old state
    return {
        "question": question,
        "rewrited_question": rewrited_question,
        "path_decsion_threchhold": 0.55,
        "n_retry": 0,
        "best_scor": -1,
        "best_response": "",
        "response": "",
        "critique": "",
        "scor": 0.0,
    }


def entry_node(state: State):
    question = state["rewrited_question"] or state["question"].strip()
    my_context, result = RAGPipline.retrive(question)
    my_list = [scor for _,scor in result]

    return {"context":my_context, "top_rlevence_score": my_list}

  
def conditional_pathdecsion(state: State):
    path_decsion_threchhold = state["path_decsion_threchhold"]
    top_rlevence_score = state["top_rlevence_score"]
    for scor in top_rlevence_score:
        if scor >= path_decsion_threchhold:
            return "to_rag_pipline_node"

    return "to_model_node" 

def rag_pipline_node(state: State):
    question = state["rewrited_question"].strip()
    my_context = state["context"]
    answer = RAGPipline.answer(question= question, context= my_context).content
    json_last_line = LlmjudgePipline.llm_judge(question= question, answer= answer, reference= my_context)
    scor = ((json_last_line["correctness"] + json_last_line["clarity"] + json_last_line["precision"])/3)*2
    critique = json_last_line["critique"]
    return {"response": answer, "scor":scor, "critique":critique} 

def model_node(state: State):
    question = state["rewrited_question"]
    answer = llm_response(message=question)
    json_last_line = LlmjudgePipline.llm_judge(question= question, answer= answer, reference= "")
    scor = ((json_last_line["correctness"] + json_last_line["clarity"] + json_last_line["precision"])/3)*2
    critique = json_last_line["critique"]
    return {"response": answer, "scor": scor,"critique":critique} 

reformulation_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a query reformulator.
    Given the original query, the previous failed answer, and the critique explaining why it failed,
    rewrite the query to be clearer and more specific so the agent can answer it correctly.
    Respond ONLY with the reformulated query as plain text."""),
    ("human", "Original Query: {query}\nPrevious Answer: {previous_answer}\nCritique: {critique}")

])


reformulation_chain = reformulation_prompt | my_model | StrOutputParser()

def validation_node(state: State):
    answer = state["response"]
    scor = state["scor"]
    critique = state["critique"]
    best_responce = state.get("best_response", "")
    best_scor = state.get("best_scor", -1)

    if scor > best_scor:
        best_scor = scor
        best_responce = answer

    return {"best_scor": best_scor,"scor":scor, "best_response": best_responce, "critique": critique }

def rewrite_node(state: State):
    new_question = reformulation_chain.invoke({"query":state["rewrited_question"] or state["question"], 
                                               "previous_answer": state["response"],
                                               "critique": state["critique"]})
    return {"rewrited_question": new_question.strip(), "n_retry":state.get("n_retry", 0)+1}

def conditional_after_validation(state: State):
    scor = state["scor"]

    if scor >= 7:
        return "pass"
    if state.get("n_retry", 0)>= 2:
        return "pass"
    return "to_rewrite_node"

def finalize_node(state: State):
    # the only node that writes to messages which contine the original question and the best final answer
    return {"messages": [HumanMessage(content= state["question"]),
                         AIMessage(content= state["best_response"])]}

def build_graph(pdf_path: str | None = None):
 #the graph
    builder = StateGraph(State)

    #node creation
    builder.add_node("prepare_node", prepare_node)
    builder.add_node("entry_node", entry_node)
    builder.add_node("rag_pipline_node", rag_pipline_node)
    builder.add_node("model_node", model_node)
    builder.add_node("validation_node", validation_node)
    builder.add_node("rewrite_node", rewrite_node)
    builder.add_node("finalize_node", finalize_node)

    #edgs
    builder.add_edge(START, "prepare_node")
    builder.add_edge("prepare_node", "entry_node")
    builder.add_conditional_edges(
        "entry_node",
        conditional_pathdecsion,
        {"to_rag_pipline_node": "rag_pipline_node",
        "to_model_node": "model_node",
        },
    )
    builder.add_edge("rag_pipline_node", "validation_node")
    builder.add_edge("model_node", "validation_node")
    builder.add_conditional_edges(
        "validation_node",
        conditional_after_validation,
        {
            "pass": "finalize_node",
            "to_rewrite_node": "rewrite_node",
        },

    )
    builder.add_edge("rewrite_node", "entry_node" )
    builder.add_edge("finalize_node", END)

    #now run it once
    if pdf_path is not None:
        RAGPipline.fill(pdf_path)

    pool = ConnectionPool(
        conninfo=DB_URL, max_size=5, open=True,
        check=ConnectionPool.check_connection,   
        max_idle=240,                            
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    )
    checkpointer = PostgresSaver(pool)
    checkpointer.setup()
    return builder.compile(checkpointer=checkpointer)

#this just for current testing 
def ask(graph, question: str, thread_id: str) -> str:
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke({"question": question}, config=config)
    return result["best_response"], result["best_scor"]



if __name__ == "__main__":

    my_graph = build_graph()
    #the first question
    responce, best_scor = ask(graph= my_graph,question= "Who founded the club?", thread_id= "test_1" )
    #check what ever the history information is used
    #responce_2, best_scor_2 = ask(graph= my_graph,question= "Is Game of Thrones the best show of all time?", thread_id= "test_1" )
    #standalone question 
    responce_3, best_scor_3 = ask(graph= my_graph,question= "When does the club meet?", thread_id= "test_1" )
    #general qustion to see what ever we really identify the model question for the rag pipline one
    responce_4, best_score_4 = ask(graph= my_graph,question= "Is Game of Thrones the best show of all time?", thread_id= "test_1" )

    print(responce,"\n", best_scor)
    #print(responce_2,"\n", best_scor_2)
    print(responce_3,"\n", best_scor_3)
    print(responce_4,"\n", best_score_4)


'''
Tow goals:
1. add the postersql checkpointer, and used the last 6 message for context 
2. in the entry node the question befor passing it to the retrivel rag.retrive is should be rewrited in to take the last 6 message by
consediration for context so the question like "what about the scond one" are well used 

'''








'''


"system", """You are a strict answer validator. 
        You will receive a user query, the tool used, and the agent's answer.
        Score the answer from 0 to 10 based on:
        - Relevance to the query
        - Groundedness (no hallucination)
        - Completeness
        - Correct tool usage
        Respond ONLY with valid JSON, no explanation, no markdown:
        {{"score": <float>, "passed": <bool>, "critique": "<what is wrong or missing>"}}
        passed is true if score >= 7.5, false otherwise."""),
    ("human", "Query: {user_query}\nTool Used: {tool}\nAnswer: {answer}")

("system", """You are a query reformulator.
    Given the original query, the previous failed answer, and the critique explaining why it failed,
    rewrite the query to be clearer and more specific so the agent can answer it correctly.
    Respond ONLY with the reformulated query as plain text."""),
    ("human", "Original Query: {query}\nPrevious Answer: {previous_answer}\nCritique: {critique}")
'''

   
    




'''
{
    "what_routing_function_returns": "actual_node_name_in_graph",
}
'''   










'''while True:
    try:
        user_input = input("User: ")
        if user_input == "exit":
            break

        
    
        resulte = llm_response(message=user_input)
        print("Model: ",resulte)
        #usage_list.append(resulte.usage_metadata['total_tokens'])
        agent_tracking()
        
    except APIConnectionError as e:
        print(f"It's seamse like you off line , try to conecte first")  
    except RateLimitError as e:
        print(f"You seem you hit your limite: {e}")      '''


     
#the state that i can get from the langsmith
'''{
  "run_count": 123,
  "latency_p50": 123,
  "latency_p99": 123,
  "first_token_p50": 123,
  "first_token_p99": 123,
  "total_tokens": 123,
  "prompt_tokens": 123,
  "completion_tokens": 123,
  "median_tokens": 123,
  "completion_tokens_p50": 123,
  "prompt_tokens_p50": 123,
  "tokens_p99": 123,
  "completion_tokens_p99": 123,
  "prompt_tokens_p99": 123,
  "last_run_start_time": "2023-11-07T05:31:56Z",
  "feedback_stats": {},
  "run_facets": [
    {}
  ],
  "error_rate": 123,
  "streaming_rate": 123,
  "total_cost": 123,
  "prompt_cost": 123,
  "completion_cost": 123,
  "cost_p50": 123,
  "cost_p99": 123,
  "prompt_token_details": {},
  "completion_token_details": {},
  "prompt_cost_details": {},
  "completion_cost_details": {}
}'''














"""
AIMessage(content='The English sentence "I love programming" can
be translated to French as "J\'aime programmer". The word
"programming" is translated as "programmer" in French.',

response_metadata={'token_usage': {'completion_tokens': 38,
'prompt_tokens': 28, 'total_tokens': 66, 'completion_time':
0.057975474, 'prompt_time': 0.005366091, 'queue_time': None,
'total_time': 0.063341565}, 'model_name': 'llama-3.1-8b-instant',
'system_fingerprint': 'fp_c5f20b5bb1', 'finish_reason': 'stop',
'logprobs': None}, id='run-ecc71d70-e10c-4b69-8b8c-b8027d95d4b8-0')
"""
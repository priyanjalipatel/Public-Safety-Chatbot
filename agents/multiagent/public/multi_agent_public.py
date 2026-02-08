"""
Public Multi-Agent Chatbot
--------------------------
- SQL Agent: crime trends
- RAG Agent: safety advice
"""

from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os

from agents.multiagent.public.sql_agent_public import sql_graph_public
from agents.multiagent.public.rag_agent_public import rag_chain_public

load_dotenv()

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    groq_api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.0  # optional, default may vary
)

# ------------------ State ------------------

class AgentState(TypedDict):
    question: str
    route: Literal["sql", "rag", "out"]
    answer: str

# ------------------ Router ------------------


def supervisor(state: AgentState):
    prompt = f"""
    Classify the user question into exactly one category:
    - sql (numbers, trends, statistics)
    - rag (safety advice, guidelines)
    - out (unrelated)

    Question: {state['question']}
    Answer with only: sql | rag | out
    """

    route = llm.invoke(prompt).content.strip().lower()

    if route not in {"sql", "rag", "out"}:
        route = "out"

    state["route"] = route
    return state

# ------------------ Nodes ------------------

def sql_node(state: AgentState):
    result = sql_graph_public.invoke({"question": state["question"]})
    state["answer"] = result["answer"]

    return state

def rag_node(state: AgentState):
    print("🧠 Routed to RAG (FAISS)")
    try:
        state["answer"] = rag_chain_public(state["question"])
    except Exception as e:
        state["answer"] = (
            "The document is large. "
            "Please ask a more specific question "
            "or narrow it to a single topic."
        )
    return state

def out_node(state: AgentState):
    state["answer"] = "This chatbot provides public safety trends and guidance only."
    return state

# ------------------ Graph ------------------

graph = StateGraph(AgentState)

graph.add_node("supervisor", supervisor)
graph.add_node("sql", sql_node)
graph.add_node("rag", rag_node)
graph.add_node("out", out_node)

graph.add_edge(START, "supervisor")

graph.add_conditional_edges(
    "supervisor",
    lambda s: s["route"],
    {
        "sql": "sql",
        "rag": "rag",
        "out": "out"
    }
)

graph.add_edge("sql", END)
graph.add_edge("rag", END)
graph.add_edge("out", END)

app_public = graph.compile()

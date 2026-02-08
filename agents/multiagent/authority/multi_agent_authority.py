"""
Authority Multi-Agent Manager
-----------------------------
For authorized users only (law enforcement / admins)

Agents:
- SQL Authority Agent → crime_data.db (raw + aggregated)
- RAG Authority Agent → internal PDFs (SOPs, guidelines)
"""

import os
import json
from datetime import datetime
from typing import TypedDict, Annotated, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.checkpoint.memory import MemorySaver

from agents.multiagent.authority.sql_agent_authority import sql_graph_authority
from agents.multiagent.authority.rag_agent_authority import rag_chain_authority

load_dotenv()

# ------------------ LLM ------------------

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    groq_api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.0  # optional, default may vary
)

# ------------------ Logging ------------------

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
LOG_FILE = os.path.join(BASE_DIR, "logs", "authority_chatbot_logs.jsonl")

def save_log(event: dict):
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    event["timestamp"] = datetime.utcnow().isoformat()
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")

# ------------------ State ------------------

class AgentState(TypedDict):
    user_id: str
    role: Literal["authority"]
    question: str
    original_question: str
    messages: Annotated[list, add_messages]
    evaluation: Literal["Yes", "No"]

# ------------------ Authorization ------------------

def authorize(state: AgentState):
    if not state.get("user_id") or state.get("role") != "authority":
        return Command(
            update={
                "messages": [
                    AIMessage(content="Unauthorized access.", name="auth")
                ]
            },
            goto=END,
        )
    return state

# ------------------ Query Rewriter ------------------

def rewrite_question(state: AgentState):
    system_prompt = """
    You are an assistant for law enforcement analytics.
    Rephrase the question only for clarity.
    Do NOT add assumptions.
    Do NOT change scope.
    """

    response = llm.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": state["question"]}
    ])

    state["original_question"] = state["question"]
    state["question"] = response.content.strip()

    save_log({
        "user_id": state["user_id"],
        "agent": "rewrite_question",
        "question": state["question"]
    })

    return state

# ------------------ Supervisor ------------------

class SupervisorDecision(BaseModel):
    next: Literal["sql", "rag", "out_of_scope"]
    reason: str

def supervisor(state: AgentState):
    prompt = f"""
    You are a router for an authority-only public safety assistant.

    Classify the user question into exactly ONE category:

    - sql → numbers, statistics, crime counts, trends, internal data
    - rag → policies, SOPs, procedures, guidelines, internal manuals
    - out → unrelated or unsupported questions

    Question:
    {state['question']}

    Answer with ONLY one word:
    sql | rag | out
    """

    route = llm.invoke(prompt).content.strip().lower()

    if route not in {"sql", "rag", "out"}:
        route = "out"

    state["route"] = route
    return state

# ------------------ SQL Node ------------------

def sql_node(state: AgentState):
    result = sql_graph_authority.invoke({
        "user_id": state["user_id"],
        "question": state["question"]
    })

    answer = result.get("answer", "No data available.")

    save_log({
        "user_id": state["user_id"],
        "agent": "sql_authority",
        "question": state["question"]
    })

    return Command(
        update={
            "messages": [
                AIMessage(content=answer, name="sql_authority")
            ]
        },
        goto="evaluate",
    )

# ------------------ RAG Node ------------------

def rag_node(state: AgentState):
    print("🧠 Routed to AUTHORITY RAG (FAISS)")

    try:
        answer = rag_chain_authority(
            question=state["question"],
            user_id=state["user_id"]
        )

        state["answer"] = answer

        # optional: log access
        save_log({
            "user_id": state["user_id"],
            "agent": "rag_authority",
            "question": state["question"]
        })

    except Exception as e:
        state["answer"] = (
            "The requested policy or document is large. "
            "Please narrow your query to a specific SOP, rule, or guideline."
        )

    return state

# ------------------ Evaluation ------------------

class Evaluation(BaseModel):
    relevance: Literal["Yes", "No"]
    reason: str

def evaluate(state: AgentState):
    decision = llm.with_structured_output(Evaluation).invoke([
        {"role": "system", "content": "Evaluate relevance of the answer."},
        {"role": "user", "content": state["messages"][-1].content}
    ])

    state["evaluation"] = decision.relevance

    save_log({
        "user_id": state["user_id"],
        "agent": "evaluation",
        "result": decision.relevance
    })

    return state

# ------------------ Out of Scope ------------------

def out_of_scope(state: AgentState):
    return Command(
        update={
            "messages": [
                AIMessage(
                    content="This system is restricted to crime analytics and internal procedures.",
                    name="out_of_scope"
                )
            ]
        },
        goto=END,
    )

# ------------------ Graph ------------------

graph = StateGraph(AgentState)

graph.add_node("authorize", authorize)
graph.add_node("rewrite", rewrite_question)
graph.add_node("supervisor", supervisor)
graph.add_node("sql", sql_node)
graph.add_node("rag", rag_node)
graph.add_node("evaluate", evaluate)
graph.add_node("out_of_scope", out_of_scope)

graph.add_edge(START, "authorize")
graph.add_edge("authorize", "rewrite")
graph.add_edge("rewrite", "supervisor")

graph.add_edge("sql", "evaluate")
graph.add_edge("rag", "evaluate")
graph.add_edge("out_of_scope", END)
graph.add_edge("evaluate", END)

app_authority = graph.compile(checkpointer=MemorySaver())

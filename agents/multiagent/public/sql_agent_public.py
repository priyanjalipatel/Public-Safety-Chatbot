"""
Public SQL Agent
----------------
- Read-only access
- Aggregated crime & accident statistics
- No personal data
- No raw incidents
"""

import os
from typing import TypedDict, Literal
from sqlalchemy import create_engine
from langchain_community.utilities import SQLDatabase
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

load_dotenv()

# ------------------ LLM ------------------

llm = ChatGroq(
    model="llama-3.1-8b-instant",  # or another supported Groq model
    groq_api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.0
)

# ------------------ Database ------------------

DB_PATH = os.getenv("CRIME_DB_PATH", "data/crime_data.db")
engine = create_engine(f"sqlite:///{DB_PATH}")

db = SQLDatabase(
    engine=engine,
    include_tables=[
        "crime_city_year_domain",
        "crime_national_year_domain",
        "crime_city_year_description"
    ]
)

# ------------------ State ------------------

class State(TypedDict):
    question: str
    sql_query: str
    sql_result: str
    answer: str
    status: Literal["success", "unsafe"]

# ------------------ Safety Guard ------------------

def safety_check(state: State):
    unsafe_keywords = [
        "who committed",
        "name of",
        "exact address",
        "predict",
        "next crime",
        "individual",
    ]

    q = state["question"].lower()
    if any(k in q for k in unsafe_keywords):
        state["status"] = "unsafe"
    else:
        state["status"] = "success"

    return state

# ------------------ SQL Generation ------------------

SQL_SYSTEM_PROMPT = """
You generate SQLite queries for PUBLIC crime trend analysis.

Rules:
- Use ONLY aggregated tables
- NEVER reference raw incidents
- NEVER include personal identifiers
- NEVER predict future crimes
- Use GROUP BY and COUNT when appropriate

Allowed tables:
{table_info}

Return ONLY the SQL query.
"""

sql_prompt = ChatPromptTemplate.from_messages([
    ("system", SQL_SYSTEM_PROMPT),
    ("user", "Question: {question}")
])

def write_query(state: State):
    prompt = sql_prompt.invoke({
        "question": state["question"],
        "table_info": db.get_table_info()
    })
    state["sql_query"] = llm.invoke(prompt).content
    return state

# ------------------ Execute SQL ------------------

from langchain_community.tools.sql_database.tool import QuerySQLDatabaseTool

def execute_query(state: State):
    tool = QuerySQLDatabaseTool(db=db)
    state["sql_result"] = tool.invoke(state["sql_query"])
    return state

# ------------------ Answer Generation ------------------

def generate_answer(state: State):
    prompt = f"""
    You are a public safety analytics assistant.

    Question:
    {state['question']}

    Data:
    {state['sql_result']}

    Explain trends clearly.
    Avoid fear-based language.
    Do not speculate.
    """
    state["answer"] = llm.invoke(prompt).content
    return state

# ------------------ Graph ------------------

graph = StateGraph(State)

graph.add_node("safety_check", safety_check)
graph.add_node("write_query", write_query)
graph.add_node("execute_query", execute_query)
graph.add_node("generate_answer", generate_answer)

graph.add_edge(START, "safety_check")

graph.add_conditional_edges(
    "safety_check",
    lambda s: "generate_answer" if s["status"] == "unsafe" else "write_query",
    {
        "write_query": "write_query",
        "generate_answer": "generate_answer"
    }
)

graph.add_edge("write_query", "execute_query")
graph.add_edge("execute_query", "generate_answer")
graph.add_edge("generate_answer", END)

sql_graph_public = graph.compile()

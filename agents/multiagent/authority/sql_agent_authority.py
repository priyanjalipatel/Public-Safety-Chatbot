"""
Authorized SQL Agent (Authority / Management)
--------------------------------------------
- Requires authenticated user_id
- Can access raw + aggregated crime data
- Audit & analytics only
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
        "crime_city_year_description",
        "indian_crimes_raw"   # 🔒 restricted table
    ]
)

# ------------------ State ------------------

class State(TypedDict):
    user_id: str
    question: str
    sql_query: str
    sql_result: str
    answer: str
    status: Literal["ok", "unauthorized"]

# ------------------ Authorization ------------------

def authorize(state: State):
    if not state.get("user_id"):
        state["status"] = "unauthorized"
    else:
        state["status"] = "ok"
    return state

# ------------------ SQL Generation ------------------

SQL_SYSTEM_PROMPT = """
You generate SQL for AUTHORIZED CRIME ANALYTICS.

Rules:
- User is an authorized authority
- You MAY query raw table indian_crimes_raw
- NO victim identification
- NO naming suspects
- NO predictions
- Focus on audits, trends, closure rates

Tables available:
{table_info}

Return ONLY valid SQLite SQL.
"""

sql_prompt = ChatPromptTemplate.from_messages([
    ("system", SQL_SYSTEM_PROMPT),
    ("user", "{question}")
])

def write_query(state: State):
    if state["status"] != "ok":
        return state

    prompt = sql_prompt.invoke({
        "question": state["question"],
        "table_info": db.get_table_info()
    })

    state["sql_query"] = llm.invoke(prompt).content
    return state

# ------------------ Execute SQL ------------------

from langchain_community.tools.sql_database.tool import QuerySQLDatabaseTool

def execute_query(state: State):
    if state["status"] != "ok":
        return state

    tool = QuerySQLDatabaseTool(db=db)
    state["sql_result"] = tool.invoke(state["sql_query"])
    return state

# ------------------ Answer Generation ------------------

def generate_answer(state: State):
    if state["status"] != "ok":
        state["answer"] = "Authorization required."
        return state

    prompt = f"""
    You are an internal analytics assistant.

    Question:
    {state['question']}

    Data:
    {state['sql_result']}

    Provide analytical insights.
    Avoid speculation.
    """

    state["answer"] = llm.invoke(prompt).content
    return state

# ------------------ Graph ------------------

graph = StateGraph(State)

graph.add_node("authorize", authorize)
graph.add_node("write_query", write_query)
graph.add_node("execute_query", execute_query)
graph.add_node("generate_answer", generate_answer)

graph.add_edge(START, "authorize")
graph.add_edge("authorize", "write_query")
graph.add_edge("write_query", "execute_query")
graph.add_edge("execute_query", "generate_answer")
graph.add_edge("generate_answer", END)

sql_graph_authority = graph.compile()

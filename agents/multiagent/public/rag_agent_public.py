"""
Public RAG Agent (LangChain 1.x)
--------------------------------
- Public, read-only information
- Preventive & educational
- No personal or sensitive data
from langchain_groq import ChatGroq
from langchain.chat_models import HuggingFaceChat
"""

import os
from pathlib import Path
from dotenv import load_dotenv


from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq

load_dotenv()

# ------------------ LLM ------------------

llm = ChatGroq(
    model="llama-3.1-8b-instant",  # or another supported Groq model
    groq_api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.0
)
# ------------------ Embeddings ------------------

embedding_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

# ------------------ Vector DB ------------------

BASE_DIR = Path(__file__).resolve().parents[3]
VECTOR_DB_PATH = BASE_DIR / "faiss_database_public"

vector_store = FAISS.load_local(
    str(VECTOR_DB_PATH),
    embedding_model,
    allow_dangerous_deserialization=True,
)

retriever = vector_store.as_retriever(search_kwargs={"k": 3})

# ------------------ Prompt ------------------

prompt = ChatPromptTemplate.from_template(
    """
    You are a public safety assistant.
    Use ONLY the information from the provided context.
    Do not speculate or add external knowledge.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
)

# ------------------ LCEL RAG Chain ------------------

rag_chain = (
    {
        "context": retriever,
        "question": RunnablePassthrough(),
    }
    | prompt
    | llm
)

# ------------------ Public RAG Function ------------------

def rag_chain_public(question: str) -> str:
    """
    Answer public safety questions using public documents.
    """
    response = rag_chain.invoke(question)
    return response.content

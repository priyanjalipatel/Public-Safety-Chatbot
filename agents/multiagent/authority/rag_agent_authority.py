"""
Authorized RAG Agent (LangChain 1.x)
-----------------------------------
- Internal documents only
- Requires authentication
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

# ------------------ Paths ------------------

BASE_DIR = Path(__file__).resolve().parents[3]
VECTOR_DB_PATH = BASE_DIR / "faiss_database_authority"

# ------------------ Load Vector DB ------------------

vector_store = FAISS.load_local(
    str(VECTOR_DB_PATH),
    embedding_model,
    allow_dangerous_deserialization=True,
)

retriever = vector_store.as_retriever(search_kwargs={"k": 4})

# ------------------ Prompt (authority-specific) ------------------

prompt = ChatPromptTemplate.from_template(
    """
    You are an authorized internal assistant.
    Use ONLY the provided internal documents.
    Be precise, factual, and professional.
    If the answer is not present, say:
    "Information not found in internal records."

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

# ------------------ Authority RAG Function ------------------

def rag_chain_authority(question: str, user_id: str) -> str:
    """
    Answer authority-only questions using internal documents.
    """

    if not user_id:
        return "Authorization required."

    response = rag_chain.invoke(question)
    return response.content

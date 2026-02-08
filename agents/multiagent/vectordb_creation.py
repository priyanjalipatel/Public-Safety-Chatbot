"""
Public Vector DB Creation
------------------------
- One-time ingestion for public safety documents
- Uses PDF files
- Outputs FAISS vector database
"""

import os
from pathlib import Path
from langchain_core.documents import Document
#from langchain.schema import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
#from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from dotenv import load_dotenv

load_dotenv()

# ------------------ Paths ------------------

BASE_DIR = Path("/home/equipo/Documents/Business/Chatbot/")
#BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "public_docs"
VECTOR_DB_DIR = BASE_DIR / "faiss_database_public"

PDF_FILES = [
    DATA_DIR / "safe-cities-the-india-story.pdf",
    DATA_DIR / "Crimes-Against-Women-in-India-Trends-Challenges-and-Policy-Responses.pdf",
]

# ------------------ Embeddings ------------------


embedding_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)
#embedding_model = HuggingFaceEmbeddings(
#   model_name="all-MiniLM-L6-v2"
#)

# ------------------ Text Splitter ------------------
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=50
)

#text_splitter = RecursiveCharacterTextSplitter(
#    chunk_size=500,
#   chunk_overlap=100
#)

# ------------------ Load & Chunk PDFs ------------------

documents: list[Document] = []

for pdf_path in PDF_FILES:
    loader = PyPDFLoader(str(pdf_path))
    pages = loader.load()

    chunks = text_splitter.split_documents(pages)
    for chunk in chunks:
        chunk.metadata["source"] = pdf_path.name
        documents.append(chunk)

print(f"Loaded and chunked {len(documents)} documents")

# ------------------ Create FAISS Vector Store ------------------

vector_store = FAISS.from_documents(
    documents,
    embedding_model
)

VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
vector_store.save_local(str(VECTOR_DB_DIR))

print("✅ Public FAISS vector database created successfully")

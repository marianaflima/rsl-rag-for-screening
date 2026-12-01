from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore

from src.config import load_config
from src.models import AcademicRecord
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
import json

from src.utils import assembly_rag_chain, chunk_documents, format_docs

cfg = load_config()

COLLECTION_NAME = cfg["qdrant_vector_store_collections"]["vector_rag"]
VECTOR_SIZE = cfg["models"]["embedding"]["dimensions"]
EMBEDDINGS_MODEL = cfg["models"]["embedding"]["name"]


def json_to_doc(record: AcademicRecord) -> list[Document]:
    content = f"""
    Key: {record.get('key')}
    | DOI: {record.get('doi', 'No DOI provided')}
    | Title: {record.get('title', 'No title provided')} 
    | Abstract: {record.get('abstract', 'No abstract provided')}
    | Type: {record.get('article_type', 'No types provided')}
    """
    metadata = {
        "key": record.get("key"),
        "doi": record.get("doi"),
        "title": record.get("title"),
        "abstract": record.get("abstract"),
        "authors": ", ".join(record.get("authors", [])),
        "pub_date": record.get("pub_date"),
        "url": record.get("pdf_url"),
        "type": record.get("article_type"),
        "provider": record.get("provider"),
    }

    return Document(page_content=content, metadata=metadata)


def setup_qdrant() -> None:

    client = QdrantClient(url="http://localhost:6333")

    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(collection_name=COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )
    print(
        f"Collection '{COLLECTION_NAME}' criada com sucesso (Dimensão: {VECTOR_SIZE}, Métrica: Cosine)."
    )


def assembly_retriever(chunks: list[Document]) -> EnsembleRetriever:

    embeddings = OllamaEmbeddings(
        model=EMBEDDINGS_MODEL, base_url="http://localhost:7869"
    )

    vector_store = QdrantVectorStore.from_documents(
        documents=chunks,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
        url="http://localhost:6333",
    )

    vector_retriever = vector_store.as_retriever(search_kwargs={"k": 10})

    return vector_retriever


def assembly_vector_rag():
    setup_qdrant()

    with open("data/processing/final/all-records.json") as f:
        json_documents = json.load(f)

    documents = [json_to_doc(r) for r in json_documents]

    chunks = chunk_documents(documents)
    retriever = assembly_retriever(chunks)

    chain = assembly_rag_chain(retriever)

    return chain

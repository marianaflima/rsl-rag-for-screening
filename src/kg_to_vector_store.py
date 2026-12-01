import numpy as np
import os
import uuid

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_neo4j import Neo4jGraph
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance, PointStruct

from src.config import load_config
from src.utils import assembly_rag_chain

load_dotenv()

cfg = load_config()

NEO4J_URI = os.environ["NEO4J_URI"]
NEO4J_USERNAME = os.environ["NEO4J_USERNAME"]
NEO4J_PASSWORD = os.environ["NEO4J_PASSWORD"]
QDRANT_URI = os.environ["QDRANT_URI"]
NON_WEIGHTED_KG_COLLECTION_NAME = cfg["qdrant_vector_store_collections"]["kg_non_weighted"]
WEIGHTED_KG_COLLECTION_NAME = cfg["qdrant_vector_store_collections"]["kg_weighted"]
DEEPSEEK_API_KEY = os.environ["DEEPSEEK_API_KEY"]
VECTOR_SIZE = cfg["models"]["embedding"]["dimensions"]
EMBEDDINGS_MODEL = cfg["models"]["embedding"]["name"]

embedding_model = OllamaEmbeddings(
    model=EMBEDDINGS_MODEL,
    base_url="http://localhost:7869",
    dimensions=VECTOR_SIZE,
)

neo4j = Neo4jGraph(url=NEO4J_URI, username=NEO4J_USERNAME, password=NEO4J_PASSWORD)

weights = dict(cfg["weights_for_weighted_kg"])
client = QdrantClient(url=QDRANT_URI)

def generate_nodes():
    query = "MATCH (n:Paper) RETURN apoc.map.removeKey(properties(n),'embedding') as properties"

    results = neo4j.query(query)

    nodes = []

    for r in results:
        properties = r.get("properties")

        node = {
            "key": properties.get("key"),
            "doi": properties.get("doi"),
            "paper": properties.get("paper"),
            "abstract": properties.get("abstract"),
            "provider": properties.get("provider"),
            "type": properties.get("type"),
        }
        nodes.append(node)

    return nodes


def create_non_weighted_node_vector_store(nodes):
    single_text_nodes = [
        Document(
            page_content=(
                f"Key: {n.get('key')} |"
                f"DOI: {n.get('doi')} |"
                f"Title: {n.get('paper')} |"
                f"Abstract: {n.get('abstract')} |"
                f"Type: {n.get('type')}"
            ),
            metadata=n,
        )
        for n in nodes
    ]

    if client.collection_exists(NON_WEIGHTED_KG_COLLECTION_NAME):
        client.delete_collection(collection_name=NON_WEIGHTED_KG_COLLECTION_NAME)
    
    client.create_collection(
        collection_name=NON_WEIGHTED_KG_COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )
    
    print(
        f"Collection '{NON_WEIGHTED_KG_COLLECTION_NAME}' criada com sucesso (Dimensão: {VECTOR_SIZE}, Métrica: Cosine)."
    )

    print("Inserir nós não pesados no banco de dados")

    QdrantVectorStore.from_documents(
        documents=single_text_nodes,
        collection_name=NON_WEIGHTED_KG_COLLECTION_NAME,
        embedding=embedding_model,
        url=QDRANT_URI,
    )


def create_weighted_embeddings(attr_dict, weight_dict):
    final_vector = None

    for attr, text in attr_dict.items():
        if not text:
            continue

        attribute_vector = np.array(embedding_model.embed_query(text))

        weight = weight_dict.get(attr, 0.1)

        weighted_vector = attribute_vector * weight

        if final_vector is None:
            final_vector = weighted_vector
        else:
            final_vector += weighted_vector

    norm = np.linalg.norm(final_vector)
    if norm > 0:
        final_vector = final_vector / norm

    return final_vector.tolist()


def create_weighted_node_vector_store(nodes):
    weighted_attributes_node_vectors = []

    for n in nodes:
        payload = {}
        payload["metadata"] = dict(n)
        payload["page_content"] = (
            f"Key: {n.get('key')} |"
            f"DOI: {n.get('doi')} |"
            f"Title: {n.get('paper')} |"
            f"Abstract: {n.get('abstract')} |"
            f"Type: {n.get('type')}"
        )

        vector = PointStruct(
            id=uuid.uuid4(),
            vector=create_weighted_embeddings(n, weights),
            payload=payload,
        )

        weighted_attributes_node_vectors.append(vector)

    print("Nós pesados obtidos com sucesso")

    if client.collection_exists(WEIGHTED_KG_COLLECTION_NAME):
        client.delete_collection(collection_name=WEIGHTED_KG_COLLECTION_NAME)

    client.create_collection(
        collection_name=WEIGHTED_KG_COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )

    print("Inserindo nós pesados na coleção de nós pesados...")
    client.upsert(
        collection_name=WEIGHTED_KG_COLLECTION_NAME,
        points=weighted_attributes_node_vectors,
    )


def create_non_weighted_vector_retirever_from_kg():
    non_weighted_vector_store = QdrantVectorStore.from_existing_collection(
        collection_name=NON_WEIGHTED_KG_COLLECTION_NAME, embedding=embedding_model
    )

    non_weighted_retriever = non_weighted_vector_store.as_retriever(
        search_kwargs={"k": 10}
    )

    return non_weighted_retriever

def create_weighted_vector_retirever_from_kg():
    weighted_vector_store = QdrantVectorStore.from_existing_collection(
            collection_name=WEIGHTED_KG_COLLECTION_NAME, embedding=embedding_model
        )
    weighted_retriever = weighted_vector_store.as_retriever(search_kwargs={"k": 10})

    return weighted_retriever

def build_kg_to_vector_collections():
    nodes = generate_nodes()
    create_non_weighted_node_vector_store(nodes)
    create_weighted_node_vector_store(nodes)

def assembly_weighted_kg_to_vec_rag():
    retriever = create_weighted_vector_retirever_from_kg()
    rag_chain = assembly_rag_chain(retriever)

    return rag_chain

def assembly_non_weighted_kg_to_vec_rag():
    retriever = create_non_weighted_vector_retirever_from_kg()
    rag_chain = assembly_rag_chain(retriever)

    return rag_chain
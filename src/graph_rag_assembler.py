import os

from langchain_classic.retrievers import BM25Retriever, EnsembleRetriever
from langchain_core.documents import Document
from langchain_neo4j import Neo4jGraph, Neo4jVector
from langchain_ollama import OllamaEmbeddings
from langchain_openai import ChatOpenAI

from src.config import load_config
from src.graph_creator import create_graph
from src.utils import assembly_rag_chain, chunk_documents

cfg = load_config()

VECTOR_SIZE = cfg["models"]["embedding"]["dimensions"]
EMBEDDINGS_MODEL = cfg["models"]["embedding"]["name"]
DEEPSEEK_API_KEY = os.environ["DEEPSEEK_API_KEY"]

NEO4J_URI = os.environ["NEO4J_URI"]
NEO4J_USERNAME = os.environ["NEO4J_USERNAME"]
NEO4J_PASSWORD = os.environ["NEO4J_PASSWORD"]

neo4j = Neo4jGraph(
    url=NEO4J_URI,
    username=NEO4J_USERNAME,
    password=NEO4J_PASSWORD,
)

embedding_model = OllamaEmbeddings(
    model=EMBEDDINGS_MODEL,
    base_url="http://localhost:7869",
    dimensions=VECTOR_SIZE,
)

def assembly_retriever() -> EnsembleRetriever:
    retrieval_query = """
    WITH node AS paper, score,
        'Key: ' + COALESCE(paper.key, '') 
        + '| DOI: ' + COALESCE(paper.doi, '') 
        + ' | Paper: ' + COALESCE(paper.title, '') 
        + ' | Abstract: ' + COALESCE(paper.abstract, '') AS paper_text

    RETURN
      paper_text
      + '\nAuthors: ' + apoc.text.join(
          [(paper)-[:HAS_AUTHOR]->(a:Author) | a.info], ', ')
      + '\nKeywords: ' + apoc.text.join(
          [(paper)-[:HAS_KEYWORD]->(k:Keyword) | k.info], ', ')
      + '\nTopics: ' + apoc.text.join(
          [(paper)-[:HAS_TOPIC]->(t:Topic) | t.info], ', ')
      + '\nRelated papers: ' + apoc.text.join(
          [(paper)-[:HAS_KEYWORD]->(:Keyword)<-[:HAS_KEYWORD]-(o:Paper)
            WHERE o <> paper | o.info][0..3], '\n---\n')
      AS text,
      score,
      {paper_id: elementId(paper)} AS metadata
    """

    vector_store = Neo4jVector.from_existing_graph(
        embedding=embedding_model,
        node_label="Paper",
        embedding_node_property="embedding",
        index_name="paper_index",
        text_node_properties=["title", "abstract"],
        retrieval_query=retrieval_query,
    )

    vector_retriever = vector_store.as_retriever(
        search_type="similarity", search_kwargs={"k": 10}
    )

    return vector_retriever

def assembly_graph_rag():
    create_graph()
    retriever = assembly_retriever()
    chain = assembly_rag_chain(retriever=retriever)
    return chain



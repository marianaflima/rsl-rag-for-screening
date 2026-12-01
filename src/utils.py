from datetime import date, datetime
from dataclasses import asdict
import json
import os
from pathlib import Path
from random import randint

from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_core.documents.compressor import BaseDocumentCompressor
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableSerializable
from langchain_openai import ChatOpenAI
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
)
from rank_bm25 import BM25Okapi
from typing import List

from langchain_core.documents import Document

from src.config import load_config
from src.models import BatchRecordAnalysis

cfg = load_config()
DEEPSEEK_API_KEY = os.environ["DEEPSEEK_API_KEY"]
LLM_MODEL = cfg["models"]["llm"]["model"]
LLM_BASE_URL = cfg["models"]["llm"]["base_url"]
LLM_MAX_RETRIES = cfg["models"]["llm"]["max_retries"]
LLM_TEMPERATURE = cfg["models"]["llm"]["temperature"]
LLM_TIMEOUT = cfg["models"]["llm"]["timeout"]
CHAT_TEMPLATE = cfg["screening"]["prompt_template"]


class BM25Reranker(BaseDocumentCompressor):
    top_k: int = 10

    def compress_documents(
        self, documents: List[Document], query: str, callbacks=None, **kwargs
    ) -> List[Document]:
        if not documents:
            return documents

        tokenized = [doc.page_content.split() for doc in documents]
        bm25 = BM25Okapi(tokenized)
        scores = bm25.get_scores(query.split())

        ranked = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in ranked[: self.top_k]]


def json_default(obj):
    if isinstance(obj, (date, datetime)):
        return obj.isoformat()
    return asdict(obj)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def mount_random_article_test_list(data: list[dict]) -> list[dict]:
    test_docs = []
    for i in range(10):
        rand = randint(0, len(data) - 1)
        doc = data[rand]
        test_docs.append(doc)

    return test_docs


def chunk_documents(documents: list[Document]) -> list[Document]:

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=150, separators=["\n\n", "\n", " ", ""]
    )

    chunks = text_splitter.split_documents(documents=documents)

    print("=" * 20)
    print(f"Total chunks generated: {len(chunks)}")
    print("=" * 20)

    return chunks


def assembly_rag_chain(retriever):
    compressor = BM25Reranker(top_k=10)
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=retriever,
    )

    llm = ChatOpenAI(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        timeout=LLM_TIMEOUT,
        api_key=DEEPSEEK_API_KEY,
        max_retries=LLM_MAX_RETRIES,
        base_url=LLM_BASE_URL,
    )

    structured_llm = llm.with_structured_output(BatchRecordAnalysis)

    prompt = ChatPromptTemplate.from_template(CHAT_TEMPLATE)

    rag_chain = (
        {
            "context": compression_retriever | format_docs,
            "criteria": RunnablePassthrough(),
        }
        | prompt
        | structured_llm
    )

    return rag_chain


def initialize_rory(rag_chain: RunnableSerializable):

    print("=" * 60)
    print(" " * 5, "RORY: Research Orchestration and Review sYstem", " " * 5)
    print("=" * 60)

    while True:
        query = input("\nYou: ")
        if query.lower() in ["exit", "quit"]:
            break

        response = rag_chain.invoke(query)
        print(f"\nRORY: {response}")


def load_existent_list(path: Path) -> list:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

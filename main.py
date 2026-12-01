from pathlib import Path

from src.config import load_config
from src.europe_pmc_extractor import extract_from_europe_pmc
from src.graph_creator import create_graph
from src.graph_rag_assembler import assembly_graph_rag
from src.kg_to_vector_store import (
    build_kg_to_vector_collections,
    assembly_non_weighted_kg_to_vec_rag,
    assembly_weighted_kg_to_vec_rag,
)
from src.open_alex_extractor import extract_from_openalex
from src.academic_records_transformations import apply_transformations
from src.utils import assembly_rag_chain
from src.vector_transformer import assembly_vector_rag
from src.evaluation.screening import evaluate_slr
from src.evaluation.report import generate_aggregated_report
from src.models import RecordAnalysis

cfg = load_config()

COLLECTIONS = {
    "vector": "vector",
    "graph": "graph",
    "kg_non_weighted": "kg_non_weighted",
    "kg_weighted": "kg_weighted",
}


def build_chains() -> dict:
    """
    Monta os 4 retrievers/chains de triagem.
    Retorna dicionário: config_name -> retriever (ou chain compatível).
    """
    retrievers = {}

    # Vector RAG clássico
    retrievers["vector"] = assembly_vector_rag()

    # Graph RAG (chama create_graph() internamente via assembly_graph_rag)
    retrievers["graph"] = assembly_graph_rag()

    # Garante que as coleções KG-Vector estejam populadas no Qdrant
    build_kg_to_vector_collections()

    # Hybrid / KG-Vector não-pesado
    retrievers["kg_non_weighted"] = assembly_non_weighted_kg_to_vec_rag()

    # Hybrid / KG-Vector pesado
    retrievers["kg_weighted"] = assembly_weighted_kg_to_vec_rag()

    return retrievers


def process_slr(slr_name: str, cfg: dict) -> dict:
    """
    Executa o pipeline completo para uma SLR:
    1. Extração OpenAlex + EuropePMC
    2. Transformação e unificação
    3. Criação do grafo Neo4j
    4. População das coleções Qdrant (KG-Vector)
    5. Triagem orientada por RAG para todas as queries e 4 configurações
    6. Avaliação contra baseline e retorno de métricas
    """
    print(f"\n{'='*60}")
    print(f"Processando {slr_name}")
    print(f"{'='*60}")

    # 1. Datas
    first_pub_date = cfg["dates"][slr_name]["first_pub_date"]
    last_pub_date = cfg["dates"][slr_name]["last_pub_date"]

    # 2. Queries
    openalex_queries = cfg["queries"][slr_name]["openalex"]
    europe_pmc_queries = cfg["queries"][slr_name]["europe_pmc"]

    # 3. Extração OpenAlex
    print(f"\n[1/5] Extraindo artigos do OpenAlex para {slr_name}...")
    
    extract_from_openalex(openalex_queries, first_pub_date, last_pub_date)

    # 4. Extração EuropePMC
    print(f"\n[2/5] Extraindo artigos do EuropePMC para {slr_name}...")
    extract_from_europe_pmc(europe_pmc_queries, first_pub_date, last_pub_date)

    # 5. Transformação e unificação
    print(f"\n[3/5] Aplicando transformações e unificando registros...")
    apply_transformations()

    # 6. Critérios de elegibilidade
    eligibility_criteria = cfg["screening"]["criteria"][slr_name]

    # 7. Montar retrievers (inclui criação do grafo Neo4j e populações Qdrant)
    print(f"\n[4/5] Montando retrievers, suas chain e populando bases de dados...")
    chains = build_chains()

    # 8. Triagem orientada por RAG Chain
    print(f"\n[5/5] Executando triagem orientada por RAG...")

    # Capturar predições de cada configuração
    predicted_by_config: dict[str, list[RecordAnalysis]] = {}

    for config_name, chain in chains.items():
        print(f"\n  Configuração: {config_name}")
        # Invoca a chain RAG com os critérios de elegibilidade como "query"
        # A chain retorna BatchRecordAnalysis; .results é lista de RecordAnalysis
        result = chain.invoke(eligibility_criteria)
        predicted_by_config[config_name] = result.results
    # 9. Avaliar contra baseline e retornar métricas
    print(f"\n[6/6] Avaliando resultados contra baseline...")
    slr_metrics = evaluate_slr(predicted_by_config, slr_name)

    return slr_metrics


def main() -> None:
    # Processa SLR 2 e captura métricas
    print("Iniciando processamento da SLR 2...")
    slr_2_metrics = process_slr("slr_2", cfg)

    analysis_files = Path(__file__).resolve().parent / "data" / "processing"
    slr_2_file = Path(__file__).resolve().parent / "data" / "slr_2"
    slr_2_file.mkdir(parents=True, exist_ok=True)

    analysis_files.move_into(slr_2_file)
    analysis_files.rmdir()
    
    # Processa SLR 1 e captura métricas
    print("Iniciando processamento da SLR 1...")
    slr_1_metrics = process_slr("slr_1", cfg)

    analysis_files = Path(__file__).resolve().parent / "data" / "processing"
    slr_1_file = Path(__file__).resolve().parent / "data" / "slr_1"
    slr_1_file.mkdir(parents=True, exist_ok=True)

    analysis_files.move_into(slr_1_file)
    analysis_files.rmdir()

    # Relatório agregado de ambas as SLRs
    print("\nGerando relatório agregado (slr_2 + slr_1)...")
    generate_aggregated_report(
        slr1_metrics=slr_1_metrics,
        slr2_metrics=slr_2_metrics,
        slr1_baseline=None,
        slr2_baseline=None,
        output_path="report_aggregado.md",
    )


if __name__ == "__main__":
    main()

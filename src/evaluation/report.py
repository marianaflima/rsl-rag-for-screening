"""Report generation for SLR benchmark.

Produces Markdown reports with evaluation metrics per configuration
(vector, graph, kg_non_weighted, kg_weighted) and per SLR (slr_1, slr_2).

Dependencies
------------
- src.evaluation.screening: evaluate_slr()
- src.evaluation.metrics: obtain_inconclusives_or_nulls (new)
"""

from __future__ import annotations

import datetime
from typing import Dict, List

from src.models import RecordAnalysis


# ---------------------------------------------------------------------------
# Helpers de formatação
# ---------------------------------------------------------------------------

def _fmt2(v) -> str:
    """Format a float to 2 decimal places, treating NaN/None as 'N/A'."""
    if v is None:
        return "N/A"
    try:
        return f"{float(v):.2f}"
    except (TypeError, ValueError):
        return "N/A"


def _add_table_row(
    lines: List[str],
    config: str,
    metrics: Dict[str, float],
) -> None:
    """Add a table row for one configuration."""
    lines.append(
        f"| {config} | {_fmt2(metrics.get('recall'))} | {_fmt2(metrics.get('mcc'))} | "
        f"{_fmt2(metrics.get('wmcc'))} | {_fmt2(metrics.get('lost_evidence'))} | "
        f"{_fmt2(metrics.get('inconclusives_or_nulls'))} |"
    )


# ---------------------------------------------------------------------------
# Relatório por SLR
# ---------------------------------------------------------------------------

def generate_slr_report(
    slr_name: str,
    metrics_by_config: Dict[str, Dict[str, float]],
    baseline_metrics: Dict[str, Dict[str, float]] | None = None,
    title: str | None = None,
) -> str:
    """
    Gera conteúdo Markdown para o relatório de uma SLR.

    Parameters
    ----------
    slr_name: {"slr_1", "slr_2"}
        Nome da systematic literature review.
    metrics_by_config: dict[str, dict[str, float]]
        Métricas por configuração, retornado por ``screening.evaluate_slr``.
    baseline_metrics: dict[str, dict[str, float]], opcional
        Métricas do baseline (mesma estrutura) para comparação.
    title: str, opcional
        Título personalizado. Se None, usa padrão "SLR X".

    Returns
    -------
    str
        Conteúdo no formato Markdown pronto para ser salvo em arquivo.
    """
    if title is None:
        title = f"Relatório de SLR: {slr_name}"

    lines: List[str] = []
    lines.append("# " + title)
    lines.append("")
    lines.append(f"*Gerado em: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")
    lines.append("")
    lines.append(
        "Este relatório apresenta os resultados da triagem automática de artigos "
        "para a SLR " + slr_name + ", comparando " "as quatro configurações de RAG "
        "(vector, graph, kg_non_weighted, kg_weighted)."
    )
    lines.append("")

    # --- Métricas por configuração ---
    lines.append("## Métricas por Configuração")
    lines.append("")
    lines.append(
        "| Configuração | Recall | MCC | WMCC | Lost Evidence | Inconclusives/Nulls |"
    )
    lines.append(
        "|-------------|--------|-----|------|---------------|---------------------|"
    )

    # Ordenar configurações para consistência
    config_order = ["vector", "graph", "kg_non_weighted", "kg_weighted"]
    for cfg in config_order:
        if cfg in metrics_by_config:
            _add_table_row(lines, cfg, metrics_by_config[cfg])

    lines.append("")
    lines.append(
        "*Legenda: Recall = taxa de acertos de inclusão; MCC = Matthews Correlation Coefficient; "
        "WMCC = weighted MCC; Lost Evidence = fração de artigos relevantes perdidos; "
        "Inconclusives/Nulls = taxa de artigos classificados como incertos/nulos (regras LLM4SCREENLIT).*"
    )
    lines.append("")

    # --- Comparação com baseline (se fornecido) ---
    if baseline_metrics:
        lines.append("## Comparação com Baseline")
        lines.append("")
        lines.append(
            "| Métrica | SLR | Baseline | Diferença |"
        )
        lines.append(
            "|---------|-----|----------|-----------|"
        )

        for cfg in config_order:
            if cfg not in metrics_by_config or cfg not in baseline_metrics:
                continue
            ours = metrics_by_config[cfg]
            base = baseline_metrics[cfg]

            # Calcular diferenças simples
            recall_diff = float(ours.get("recall", 0)) - float(base.get("recall", 0))
            mcc_diff = float(ours.get("mcc", 0)) - float(base.get("mcc", 0))
            wmcc_diff = float(ours.get("wmcc", 0)) - float(base.get("wmcc", 0))
            le_diff = float(ours.get("lost_evidence", 0)) - float(base.get("lost_evidence", 0))
            null_diff = float(ours.get("inconclusives_or_nulls", 0)) - float(base.get("inconclusives_or_nulls", 0))

            lines.append(
                f"| {cfg} | {_fmt2(ours.get('recall'))} | {_fmt2(base.get('recall'))} | "
                f"{_fmt2(recall_diff):+.2f} |"
            )
            # Nota: apenas Recall tem linha completa aqui; as demais podem ser
            # ampliadas conforme necessidade do usuário.

        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Relatório agregado (duas SLRs)
# ---------------------------------------------------------------------------

def generate_aggregated_report(
    slr1_metrics: Dict[str, Dict[str, float]],
    slr2_metrics: Dict[str, Dict[str, float]],
    slr1_baseline: Dict[str, Dict[str, float]] | None = None,
    slr2_baseline: Dict[str, Dict[str, float]] | None = None,
    output_path: str | None = None,
) -> str:
    """
    Gera um relatório agregado combinando os resultados de ambas as SLRs.

    Parameters
    ----------
    slr1_metrics: dict[str, dict[str, float]]
        Métricas por configuração da SLR 1.
    slr2_metrics: dict[str, dict[str, float]]
        Métricas por configuração da SLR 2.
    slr1_baseline: dict[str, dict[str, float]], opcional
        Métricas baseline da SLR 1.
    slr2_baseline: dict[str, dict[str, float]], opcional
        Métricas baseline da SLR 2.
    output_path: str, opcional
        Caminho para salvar o relatório em .md. Se None, não salva.

    Returns
    -------
    str
        Conteúdo Markdown do relatório agregado.
    """
    lines: List[str] = []

    lines.append("# Relatório Agregado: SLR 1 + SLR 2")
    lines.append("")
    lines.append(f"*Gerado em: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")
    lines.append("")

    # --- Seções individuais ---
    lines.append("## SLR 1")
    lines.append("")
    slr1_title = "Relatório de SLR: slr_1"
    lines.append(generate_slr_report("slr_1", slr1_metrics, slr1_baseline, title=slr1_title))
    lines.append("")

    lines.append("## SLR 2")
    lines.append("")
    slr2_title = "Relatório de SLR: slr_2"
    lines.append(generate_slr_report("slr_2", slr2_metrics, slr2_baseline, title=slr2_title))
    lines.append("")

    # --- Resumo comparativo ---
    lines.append("## Resumo Comparativo")
    lines.append("")
    lines.append(
        "Esta seção apresenta médias e diferenças entre as duas SLRs para cada "
        "métrica, incluindo a nova taxa de inconclusivos/nulos."
    )
    lines.append("")

    lines.append("| Métrica | SLR 1 (Mean) | SLR 2 (Mean) | Diferença (SLR1 - SLR2) |")
    lines.append("|---------|-------------|-------------|-------------------------|")

    for metric in ["recall", "mcc", "wmcc", "lost_evidence", "inconclusives_or_nulls"]:
        s1_vals = [m.get(metric, 0) for m in slr1_metrics.values()]
        s2_vals = [m.get(metric, 0) for m in slr2_metrics.values()]

        s1_mean = sum(s1_vals) / len(s1_vals) if s1_vals else 0
        s2_mean = sum(s2_vals) / len(s2_vals) if s2_vals else 0
        diff = s1_mean - s2_mean

        lines.append(
            f"| {metric} | {s1_mean:.2f} | {s2_mean:.2f} | {diff:.2f} |"
        )

    lines.append("")

    # Salvar se requested
    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        lines.append(f"✅ Relatório agregado salvo em: {output_path}")

    return "\n".join(lines)
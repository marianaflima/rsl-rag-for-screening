"""Screening analysis for SLR benchmark.

Compares retriever prediction results against baseline gold-standard
screening decisions (title/abstract level) for both SLRs.

Responsibilities
----------------
1. Load baseline CSV files from ``data/baseline/``.
2. Align predicted record statuses (INCLUDED/EXCLUDED/UNCERTAIN) with
   baseline decisions keyed by DOI or record ``key``.
3. Compute evaluation metrics (recall, MCC, WMCC, lost_evidence) using
   the functions in ``src.evaluation.metrics``.
4. Return per-configuration results that ``report.py`` can render into
   Markdown.
"""

from __future__ import annotations

import pandas as pd
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from src.config import load_config
from src.models import RecordAnalysis

from .metrics import obtain_confusion_matrix, obtain_recall, obtain_lost_evidence, obtain_mcc, obtain_wmcc, obtain_inconclusives_or_nulls


# ---------------------------------------------------------------------------
# Baseline loading
# ---------------------------------------------------------------------------

def _baseline_path(slr_name: str) -> Path:
    """Return the path to the baseline CSV for *slr_name*."""
    cfg = load_config()
    base = Path(__file__).resolve().parent.parent.parent / cfg["evaluation"]["baseline"][slr_name]
    return base


def load_title_abstract_baseline(slr_name: str) -> Dict[str, str]:
    """Extract title/abstract screening decisions from the baseline.

    Returns a mapping ``{record_key: decision}`` where *decision* is one of
    ``"INCLUDED"``, ``"EXCLUDED"`` or ``"UNCERTAIN"`` based on the title/abstract
    stage only.

    - SLR1: uses ``screening_decision`` column (EXCLUDE / INCLUDE / UNCLEAR).
    - SLR2: uses ``Decision`` column ("Exclude at title-abstract" /
      "Include" / "Exclude at full text").  Papers excluded at full text are
      considered *INCLUDED* at the title/abstract level because they passed
      that gate.
    """
    path = _baseline_path(slr_name)
    df = pd.read_csv(path)

    mapping: Dict[str, str] = {}

    if slr_name == "slr_1":
        for _, row in df.iterrows():
            key = str(row["key"]).strip()
            decision = str(row["screening_decision"]).strip().upper()
            if decision == "EXCLUDE":
                mapping[key] = "EXCLUDED"
            elif decision == "INCLUDE":
                mapping[key] = "INCLUDED"
            elif decision == "UNCLEAR":
                mapping[key] = "UNCERTAIN"
            else:
                fs = str(row.get("final_status", "")).strip().lower()
                if "excluded" in fs:
                    mapping[key] = "EXCLUDED"
                elif "included" in fs:
                    mapping[key] = "INCLUDED"
                else:
                    mapping[key] = "UNCERTAIN"

    elif slr_name == "slr_2":
        for _, row in df.iterrows():
            # Prefer DOI, fall back to Study ID
            key = str(row["DOI"]).strip() or str(row["Study ID"]).strip()
            decision = str(row["Decision"]).strip()
            if decision == "Exclude at title-abstract":
                mapping[key] = "EXCLUDED"
            elif decision == "Include":
                mapping[key] = "INCLUDED"
            elif decision == "Exclude at full text":
                # Passed title/abstract → considered INCLUDED at this level
                mapping[key] = "INCLUDED"
            else:
                mapping[key] = "UNCERTAIN"
    else:
        raise ValueError(f"SLR {slr_name} não suportado")

    return mapping


# ---------------------------------------------------------------------------
# Prediction–baseline alignment
# ---------------------------------------------------------------------------

def align_predictions_with_baseline(
    predicted: List[RecordAnalysis],
    baseline: Dict[str, str],
) -> tuple[List[int], List[int]]:
    """Convert a list of ``RecordAnalysis`` and a *baseline* dict into
    ``(y_true, y_pred)`` integer lists suitable for metric computation.

    Records present in the baseline but missing from the predictions are
    treated as EXCLUDED (label 0).
    """
    # Build lookup: key → predicted status
    predicted_lookup: Dict[str, str] = {}
    for rec in predicted:
        predicted_lookup[rec.key] = rec.classification

    y_true: List[int] = []
    y_pred: List[int] = []

    for key, true_decision in baseline.items():
        # True label: 1 only if baseline says INCLUDED
        y_true.append(1 if true_decision == "INCLUDED" else 0)

        # Predicted label
        if key in predicted_lookup:
            predicted_status = predicted_lookup[key]
        else:
            # Missing prediction → treat as excluded
            predicted_status = "EXCLUDED"

        y_pred.append(1 if predicted_status == "INCLUDED" else 0)

    return y_true, y_pred


# ---------------------------------------------------------------------------
# Per-SLR comparison
# ---------------------------------------------------------------------------

def compare_screening_configs(
    configs_records: Dict[str, List[RecordAnalysis]],
    slr_name: str,
) -> Dict[str, Dict[str, float]]:
    """Compare predicted results across configurations against the baseline
    for one SLR.

    Parameters
    ----------
    configs_records: dict[str, list[RecordAnalysis]]
        Mapping from configuration name (``"vector"``, ``"graph"``, etc.)
        to a list of ``RecordAnalysis`` predicted for that config.
    slr_name: {"slr_1", "slr_2"}

    Returns
    -------
    dict[str, dict[str, float]]
        Mapping ``{config_name: {"recall": float, "mcc": float, "wmcc": float,
        "lost_evidence": float, "confusion_matrix": list}}``.
    """
    baseline = load_title_abstract_baseline(slr_name)

    metrics_per_config: Dict[str, Dict[str, float]] = {}

    for config_name, records in configs_records.items():
        y_true, y_pred = align_predictions_with_baseline(records, baseline)

        # Confusion matrix (used for MCC / WMCC)
        cm = obtain_confusion_matrix(y_pred=y_pred, y_true=y_true)

        metrics_per_config[config_name] = {
            "recall": obtain_recall(y_pred=y_pred, y_true=y_true),
            "mcc": obtain_mcc(cm),
            "wmcc": obtain_wmcc(cm),
            "lost_evidence": obtain_lost_evidence(y_pred=y_pred, y_true=y_true),
            "inconclusives_or_nulls": obtain_inconclusives_or_nulls(y_true, y_pred),
            "confusion_matrix": [cm.tolist()] if hasattr(cm, "tolist") else cm,
        }

    return metrics_per_config


# ---------------------------------------------------------------------------
# High‑level helper used by main.py
# ---------------------------------------------------------------------------

def evaluate_slr(
    results_by_config: Dict[str, List[RecordAnalysis]],
    slr_name: str,
) -> Dict[str, Dict[str, float]]:
    """Evaluate one SLR's results against its baseline.

    Parameters
    ----------
    results_by_config: dict[str, list[RecordAnalysis]]
        Mapping from configuration name to a list of ``RecordAnalysis``
        predicted for that configuration.
    slr_name: {"slr_1", "slr_2"}

    Returns
    -------
    dict[str, dict[str, float]]
        Per‑configuration metrics as returned by ``compare_screening_configs``.
    """
    return compare_screening_configs(results_by_config, slr_name)
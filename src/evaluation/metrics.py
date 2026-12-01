import pandas as pd
from sklearn.metrics import confusion_matrix, recall_score

from src.config import load_config

cfg = load_config()

OUTCOME_FILE = cfg["evaluation"]["output_dir"]

def obtain_confusion_matrix(y_pred, y_true):
    cm = confusion_matrix(y_pred=y_pred, y_true=y_true)
    return cm

def obtain_recall(y_pred, y_true):
    recall = recall_score(y_true=y_true, y_pred=y_pred)
    return round(recall, 2)

def obtain_lost_evidence(y_pred, y_true):
    lost_evidence = 1 - recall_score(y_pred=y_pred, y_true=y_true)
    return round(lost_evidence, 2)

def obtain_mcc(cm):
    tn, fp, fn, tp = cm.ravel()

    numerator = (tp * tn) - (fp * fn)
    denominator = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    denominator **= 0.5

    mcc = numerator / denominator

    return round(mcc, 2)

def obtain_wmcc(cm):
    tn, fp, fn, tp = cm.ravel()

    tp *= 10
    fn *= 10
    
    numerator = (tp * tn) - (fp * fn)
    denominator = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    denominator **= 0.5

    wmcc = numerator / denominator

    return round(wmcc, 2)

def obtain_inconclusives_or_nulls(y_true: list[int], y_pred: list[int]) -> float:
    total = len(y_true)
    if total == 0:
        return 0.0

    null_count = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    nulls_percentage = null_count / total

    return round(nulls_percentage, 2)


    
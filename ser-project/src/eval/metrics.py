import json
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix
from src import config as C


# ── Metrics ───
def compute(y_true, y_pred, n_classes):
    labels = list(range(n_classes))
    return dict(
        wa=float(accuracy_score(y_true, y_pred)),
        uar=float(recall_score(y_true, y_pred, labels=labels, average='macro', zero_division=0)),
        macro_f1=float(f1_score(y_true, y_pred, labels=labels, average='macro', zero_division=0)),
        confusion=confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    )


# ── Summary (always rebuilt from metrics.json files) ───
def rebuild_summary():
    rows = []
    for p in sorted(C.EXPERIMENTS_DIR.glob('*/metrics.json')):
        m = json.loads(p.read_text())
        rows.append({k: v for k, v in m.items() if k != 'confusion'})
    df = pd.DataFrame(rows)
    df.to_csv(C.RESULTS_DIR / 'summary.csv', index=False)
    return df

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

response_mapping = {
    0: "Complete Response",
    1: "Partial Response",
    2: "Stable Disease",
    3: "Progressive Disease"
}

def compute_all_metrics(y_true, y_pred_prob):
    y_true = np.array(y_true)
    y_pred_prob = np.array(y_pred_prob)
    y_pred = np.argmax(y_pred_prob, axis=1)

    metrics = {}
    for cls in range(y_pred_prob.shape[1]):
        cls_true = (y_true == cls).astype(int)
        cls_pred = (y_pred == cls).astype(int)
        prob = y_pred_prob[:, cls]

        tp = int((cls_true & cls_pred).sum())
        fp = int(((1 - cls_true) & cls_pred).sum())
        fn = int((cls_true & (1 - cls_pred)).sum())
        tn = int(((1 - cls_true) & (1 - cls_pred)).sum())

        tpr = tp / (tp + fn) if tp + fn > 0 else 0.0
        tnr = tn / (tn + fp) if tn + fp > 0 else 0.0
        ba  = 0.5 * (tpr + tnr)
        f1  = (2 * tp) / (2 * tp + fp + fn) if 2 * tp + fp + fn > 0 else 0.0
        ap  = average_precision_score(cls_true, prob) if np.unique(cls_true).size > 1 else 0.0
        try:
            roc = roc_auc_score(cls_true, prob)
        except:
            roc = 0.0

        metrics[response_mapping[cls]] = {
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "BalancedAccuracy": ba,
            "F1": f1,
            "TPR": tpr,
            "TNR": tnr,
            "AveragePrecision": ap,
            "AUROC": roc
        }
    return metrics

def compute_ranked_scores(submission_metrics):
    """
    submission_metrics: dict mapping submission_name -> per-class metrics dict
    We rank submissions by class and metric (F1, AP), then average ranks.
    Returns dict submission_name -> average_rank.
    """
    submissions = list(submission_metrics.keys())
    classes = list(next(iter(submission_metrics.values())).keys())
    metrics_to_rank = ["F1", "AveragePrecision"]

    # Collect ranks
    ranks = {sub: [] for sub in submissions}
    for cls in classes:
        for metric in metrics_to_rank:
            # list of (sub, value)
            vals = [(sub, submission_metrics[sub][cls][metric]) for sub in submissions]
            vals.sort(key=lambda x: x[1], reverse=True)  # higher is better
            for rank, (sub, _) in enumerate(vals, start=1):
                ranks[sub].append(rank)

    # average rank per submission
    avg_rank = {sub: float(np.mean(ranks[sub])) for sub in submissions}
    return avg_rank

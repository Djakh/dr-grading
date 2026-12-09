"""Derive narrative facts (rankings, confusions, per-class results) from the metrics files,
so every number quoted in the documents comes from results/ and nothing is typed by hand."""
import numpy as np
import pandas as pd

from docs.common import KEYS, NAMES, SHORT, CLASS_NAMES


def facts(d):
    t, cmp = d["test"], d["cmp"]
    f = {}
    by = lambda m: max(KEYS, key=lambda k: t[k][m])  # noqa: E731
    f["best_f1"] = by("macro_f1")
    f["best_acc"] = by("accuracy")
    f["best_qwk"] = by("qwk")
    f["best_auc"] = by("macro_roc_auc_ovr")
    f["fastest"] = min(KEYS, key=lambda k: t[k]["inference_ms_batch1"])
    f["slowest"] = max(KEYS, key=lambda k: t[k]["inference_ms_batch1"])
    f["rank_f1"] = sorted(KEYS, key=lambda k: -t[k]["macro_f1"])
    # per-class recall/F1 table
    rows = []
    for c, name in enumerate(CLASS_NAMES):
        r = {"Grade": SHORT[c], "Support": t[KEYS[0]]["per_class"][name]["support"]}
        for k in KEYS:
            pc = t[k]["per_class"][name]
            r[f"{NAMES[k]} R"] = pc["recall"]
            r[f"{NAMES[k]} F1"] = pc["f1"]
            r[f"{NAMES[k]} AUC"] = pc["roc_auc"]
        rows.append(r)
    f["per_class"] = pd.DataFrame(rows)
    # aggregated confusions across models
    cms = {k: np.array(t[k]["confusion_matrix"]) for k in KEYS}
    f["cms"] = cms
    tot = sum(cms.values())
    off = [(tot[i, j], i, j) for i in range(5) for j in range(5) if i != j]
    off.sort(reverse=True)
    f["top_confusions"] = [(SHORT[i], SHORT[j], int(v), int(tot[i].sum())) for v, i, j in off[:5]]
    adj = sum(tot[i, j] for i in range(5) for j in range(5) if abs(i - j) == 1)
    err = tot.sum() - np.trace(tot)
    f["adjacent_error_share"] = adj / err
    far = sum(tot[i, j] for i in range(5) for j in range(5) if abs(i - j) >= 2)
    f["far_error_share"] = far / err
    # hardest grade (lowest mean recall)
    rec = {SHORT[c]: np.mean([t[k]["per_class"][CLASS_NAMES[c]]["recall"] for k in KEYS]) for c in range(5)}
    f["mean_recall_by_grade"] = rec
    f["hardest"] = min(rec, key=rec.get)
    f["easiest"] = max(rec, key=rec.get)
    # severe -> moderate confusion per model
    f["severe_to_moderate"] = {k: int(cms[k][3, 2]) for k in KEYS}
    f["mild_recall"] = {k: t[k]["per_class"]["Mild"]["recall"] for k in KEYS}
    f["severe_recall"] = {k: t[k]["per_class"]["Severe"]["recall"] for k in KEYS}
    # generalisation gap from history at best epoch
    gaps = {}
    for k in KEYS:
        h = pd.DataFrame(d["hist"][k]["history"])
        be = d["hist"][k]["best_epoch"]
        row = h[h.epoch == be].iloc[0]
        gaps[k] = {"train_f1": row.train_macro_f1, "val_f1": row.val_macro_f1, "best_epoch": be,
                   "epochs": len(h), "final_train_loss": h.train_loss.iloc[-1], "final_val_loss": h.val_loss.iloc[-1],
                   "min_val_loss": h.val_loss.min(), "min_val_loss_epoch": int(h.epoch[h.val_loss.idxmin()]),
                   "epoch_sec": h.epoch_seconds.mean()}
    f["gaps"] = gaps
    return f


def comparison_df(d):
    c = d["cmp"].copy()
    keep = ["Model", "Params (M)", "Trainable (M)", "Accuracy", "Macro-P", "Macro-R", "Macro-F1", "QWK",
            "Macro ROC-AUC", "Macro PR-AUC", "Referable-DR AUC"]
    return c[keep]


def cost_df(d):
    c = d["cmp"].copy()
    return c[["Model", "Params (M)", "Trainable (M)", "CPU ms/img (bs=1)", "CPU ms/img (bs=32)", "Cache min", "Train min", "Best epoch"]]

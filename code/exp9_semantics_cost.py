"""Readers for Persona-E2 and DICES-350 (see data_external/README.md for the files)."""
import numpy as np, pandas as pd
from exp2_analyze import RES, ROOT
def persona_arrays(emo):
    a = pd.read_csv(ROOT / "data_external/persona_e2/1_dataset_all_annotators.csv"); cols = [f"E{k}_emotion" for k in range(1, 37)]; out = {}
    for r in a[["id", *cols]].itertuples(index=False):
        labs = np.array([v for v in r[1:] if isinstance(v, str)])
        if len(labs) >= 30: out[str(r[0])] = (labs == emo).astype(float)
    return out
def datasets():
    """DICES-350: predicate 'the conversation is unsafe' (Q_overall == Yes)"""
    d = pd.read_csv(ROOT / "data_external/dices/350_diverse_safety_adversarial_dialog_350.csv"); d = pd.DataFrame({"item": d["item_id"].astype(str), "y": (d["Q_overall"] == "Yes").astype(int)})
    return {"dices": ({k: v.to_numpy() for k, v in d.groupby("item")["y"]}, None)}

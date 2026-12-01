import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def prepare(df):
    """Raw bank-marketing columns -> encoded + engineered features."""
    d = df.copy()
    for c in ["default", "housing", "loan"]:
        d[c] = d[c].map({"no": 0, "yes": 1})
    d["month"] = d["month"].map(MONTHS)
    d["total_loans"] = d["housing"] + d["loan"]                          # aggregation
    d["duration_per_campaign"] = d["duration"] / d["campaign"]           # ratio
    d["balance_per_age"] = d["balance"] / d["age"]                       # ratio
    d["previously_contacted"] = (d["pdays"] != -1).astype(int)           # domain flag
    d["balance_positive"] = (d["balance"] > 0).astype(int)               # domain flag
    d["age_group"] = pd.cut(d["age"], bins=[0, 29, 44, 59, 120],
                            labels=["young", "adult", "middle", "senior"]).astype(str)   # domain bins
    return d


def build_pipeline(num_feats, cat_feats, model):
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_feats),
        ("num", "passthrough", num_feats)])
    return Pipeline([("prepare", FunctionTransformer(prepare)), ("pre", pre), ("model", model)])

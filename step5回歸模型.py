import pandas as pd
import numpy as np
import statsmodels.formula.api as smf

PANEL_FILE = "panel_外資持股+財務+ESG.csv"
OUT = "regression_results_modelA_H1_H2_H3.txt"

df = pd.read_csv(PANEL_FILE, encoding="utf-8-sig")

# ---- rename (你自己補齊) ----
df = df.rename(columns={
    "平均外資持股比率(%)": "Foreign",
    # "代號": "stock_id",
    # "年": "year",
    # "產業別": "industry",
    # "TESG分數": "ESG_total",
    # "環境構面分數": "ESG_E",
    # "社會構面分數": "ESG_S",
    # "公司治理構面分數": "ESG_G",
    # "資產總額": "TotalAssets",
    # "ROA－綜合損益": "ROA",
    # "負債比率": "Lev",
    # "營收成長率": "Growth",
    # "Tobins Q (A)": "TobinsQ",
})

# Size
if "Size" not in df.columns and "TotalAssets" in df.columns:
    df["Size"] = np.log(df["TotalAssets"])

# winsor (可沿用你原本那段)
def winsorize(s, lo=0.01, hi=0.99):
    return s.clip(s.quantile(lo), s.quantile(hi))

for c in ["Foreign","Size","ROA","Lev","Growth","TobinsQ","ESG_total","ESG_E","ESG_S","ESG_G"]:
    if c in df.columns:
        df[c] = winsorize(df[c])

# center Size for interaction
df["Size_c"] = df["Size"] - df["Size"].mean()

# ---- common parts ----
controls = "Size + ROA + Lev + Growth + TobinsQ"
year_fe = "C(year)"

# 如果你有產業欄位，就打開這行（很建議）
# ind_fe = " + C(industry)"
ind_fe = ""   # 先留空，避免你沒有 industry 會報錯

def fit_cluster(formula, data):
    # cluster by firm
    return smf.ols(formula, data=data).fit(
        cov_type="cluster",
        cov_kwds={"groups": data["stock_id"]}
    )

results = []

# ========== H1 (Model 1) ==========
f1 = f"Foreign ~ ESG_total + {controls} + {year_fe}{ind_fe}"
m1 = fit_cluster(f1, df.dropna(subset=["Foreign","ESG_total","stock_id","year"]))
results.append(("H1 / Model(1): ESG_total main effect (Model A)", m1))

# ========== H2a (Model 2): interaction ==========
f2 = f"Foreign ~ ESG_total * Size_c + ROA + Lev + Growth + TobinsQ + {year_fe}{ind_fe}"
m2 = fit_cluster(f2, df.dropna(subset=["Foreign","ESG_total","Size_c","stock_id","year"]))
results.append(("H2a / Model(2): ESG_total x Size moderation", m2))

# ========== H2b (Model 3): E/S/G + interactions ==========
f3 = f"""
Foreign ~ (ESG_E + ESG_S + ESG_G) * Size_c
        + ROA + Lev + Growth + TobinsQ
        + {year_fe}{ind_fe}
"""
m3 = fit_cluster(f3, df.dropna(subset=["Foreign","ESG_E","ESG_S","ESG_G","Size_c","stock_id","year"]))
results.append(("H2b / Model(3): E/S/G sensitivity + moderation", m3))

# ========== H3 option B: formal test (E differs in small vs large) ==========
# define small dummy by median Size
size_med = df["Size"].median()
df["Small"] = (df["Size"] <= size_med).astype(int)

f4 = f"""
Foreign ~ ESG_E + ESG_E:Small + Size + ROA + Lev + Growth + TobinsQ
        + {year_fe}{ind_fe}
"""
m4 = fit_cluster(f4, df.dropna(subset=["Foreign","ESG_E","Small","stock_id","year"]))
results.append(("H3 / Model(4): E effect difference (E x Small)", m4))

# ---- output ----
with open(OUT, "w", encoding="utf-8") as f:
    for title, model in results:
        f.write("="*90 + "\n")
        f.write(title + "\n")
        f.write(model.summary().as_text() + "\n\n")

print("done ->", OUT)
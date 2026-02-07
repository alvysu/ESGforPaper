import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import statsmodels.api as sm

from linearmodels.panel import FamaMacBeth

PANEL_FILE = "panel_外資持股+財務+ESG.csv"
OUT = "regression_results_H1_ModelB_H2_H3_zscore_center.txt"

# =========================
# 1) Load + rename
# =========================
df = pd.read_csv(PANEL_FILE, encoding="utf-8-sig")

df = df.rename(columns={
    "平均外資持股比率(%)": "Foreign",
    "代號": "stock_id",
    "年": "year",
    "TESG分數": "ESG_total",
    "環境構面分數": "ESG_E",
    "社會構面分數": "ESG_S",
    "公司治理構面分數": "ESG_G",
    "資產總額": "TotalAssets",
    "ROA－綜合損益": "ROA",
    "負債比率": "Lev",
    "營收成長率": "Growth",
    "Tobins Q (A)": "TobinsQ",
    # 若你有產業欄位，之後可以加：
    # "產業別": "industry",
})

# =========================
# 2) Size
# =========================
if "Size" not in df.columns and "TotalAssets" in df.columns:
    df["Size"] = np.log(df["TotalAssets"])

# =========================
# 3) Winsorize
# =========================
def winsorize(s: pd.Series, lo=0.01, hi=0.99):
    ql, qh = s.quantile(lo), s.quantile(hi)
    return s.clip(ql, qh)

winsor_cols = ["Foreign","Size","ROA","Lev","Growth","TobinsQ","ESG_total","ESG_E","ESG_S","ESG_G"]
for c in winsor_cols:
    if c in df.columns:
        df[c] = winsorize(df[c])

# =========================
# 4) Centering (Size_c)
# =========================
df["Size_c"] = df["Size"] - df["Size"].mean()

# =========================
# 5) Z-score standardization (ESG_*_z)
# =========================
def zscore(s: pd.Series):
    mu = s.mean()
    sd = s.std(ddof=0)
    if sd == 0 or np.isnan(sd):
        return (s - mu)  # 保底：避免除以 0
    return (s - mu) / sd

for c in ["ESG_total", "ESG_E", "ESG_S", "ESG_G"]:
    df[c + "_z"] = zscore(df[c])

# =========================
# 6) Small dummy (median split by raw Size)
# =========================
size_med = df["Size"].median()
df["Small"] = (df["Size"] <= size_med).astype(int)

# =========================
# 7) Helpers: OLS with firm-cluster SE
# =========================
year_fe = "C(year)"
# 如果你有 industry 欄位才打開（沒有就保持空字串）
# ind_fe = " + C(industry)"
ind_fe = ""

def fit_cluster_ols(formula: str, data: pd.DataFrame):
    return smf.ols(formula, data=data).fit(
        cov_type="cluster",
        cov_kwds={"groups": data["stock_id"]}
    )

results_text = []

def add_section(title: str, model_summary_text: str):
    results_text.append("=" * 90)
    results_text.append(title)
    results_text.append("-" * 90)
    results_text.append(model_summary_text)
    results_text.append("\n")

# =========================
# H1: Model B (Fama–MacBeth)
#   Foreign ~ ESG_total_z + controls
# =========================
# FamaMacBeth 需要 panel index: (entity, time)
need_cols_h1 = ["stock_id", "year", "Foreign", "ESG_total_z", "Size", "ROA", "Lev", "Growth", "TobinsQ"]
df_h1 = df.dropna(subset=need_cols_h1).copy()
df_h1 = df_h1.set_index(["stock_id", "year"]).sort_index()

X_h1 = df_h1[["ESG_total_z", "Size", "ROA", "Lev", "Growth", "TobinsQ"]].copy()
X_h1 = sm.add_constant(X_h1, has_constant="add")
y_h1 = df_h1["Foreign"]

# 如果你想讓標準誤更保守，可用 kernel（可選）
# res_h1 = FamaMacBeth(y_h1, X_h1).fit(cov_type="kernel", kernel="bartlett", bandwidth=3)
res_h1 = FamaMacBeth(y_h1, X_h1).fit()

add_section(
    "H1 / Model(B): Fama–MacBeth (Foreign ~ ESG_total_z + controls)",
    str(res_h1.summary)
)

# =========================
# H2a: OLS + Year FE + firm cluster
#   Foreign ~ ESG_total_z * Size_c + controls + year FE
# =========================
f2 = f"Foreign ~ ESG_total_z * Size_c + ROA + Lev + Growth + TobinsQ + {year_fe}{ind_fe}"
need_cols_h2a = ["Foreign","ESG_total_z","Size_c","ROA","Lev","Growth","TobinsQ","stock_id","year"]
m2 = fit_cluster_ols(f2, df.dropna(subset=need_cols_h2a))
add_section(
    "H2a / Model(2): OLS + Year FE + cluster(firm)  [ESG_total_z x Size_c]",
    m2.summary().as_text()
)

# =========================
# H2b: OLS + Year FE + firm cluster
#   Foreign ~ (E_z + S_z + G_z) * Size_c + controls + year FE
# =========================
f3 = f"""
Foreign ~ (ESG_E_z + ESG_S_z + ESG_G_z) * Size_c
        + ROA + Lev + Growth + TobinsQ
        + {year_fe}{ind_fe}
"""
need_cols_h2b = ["Foreign","ESG_E_z","ESG_S_z","ESG_G_z","Size_c","ROA","Lev","Growth","TobinsQ","stock_id","year"]
m3 = fit_cluster_ols(f3, df.dropna(subset=need_cols_h2b))
add_section(
    "H2b / Model(3): OLS + Year FE + cluster(firm)  [(E_z+S_z+G_z) x Size_c]",
    m3.summary().as_text()
)

# =========================
# H3: OLS + Year FE + firm cluster (formal difference test)
#   Foreign ~ ESG_E_z * Small + controls + year FE
#   (包含 Small 主效果，較標準)
# =========================
f4 = f"""
Foreign ~ ESG_E_z * Small
        + Size + ROA + Lev + Growth + TobinsQ
        + {year_fe}{ind_fe}
"""
need_cols_h3 = ["Foreign","ESG_E_z","Small","Size","ROA","Lev","Growth","TobinsQ","stock_id","year"]
m4 = fit_cluster_ols(f4, df.dropna(subset=need_cols_h3))
add_section(
    "H3 / Model(4): OLS + Year FE + cluster(firm)  [E_z x Small]",
    m4.summary().as_text()
)

# =========================
# Output
# =========================
with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(results_text))

print("done ->", OUT)
print(f"(Size median used for Small dummy = {size_med:.4f})")

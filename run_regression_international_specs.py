import pandas as pd
import numpy as np

import statsmodels.api as sm
from linearmodels.panel import PanelOLS, PooledOLS, RandomEffects, BetweenOLS, FamaMacBeth

PANEL_FILE = "panel_外資持股+財務+ESG.csv"
OUTPUT_FILE = "regression_results_international_specs.txt"

# ========== 1) Load ==========
df = pd.read_csv(PANEL_FILE, encoding="utf-8-sig")

rename_map = {
    "平均外資持股比率(%)": "Foreign",
    # "代號": "stock_id",
    # "年": "year",
    # "產業別": "industry",   # <- 如果你有產業欄位，打開這行
    # "TESG分數": "ESG_total",
    # "環境構面分數": "ESG_E",
    # "社會構面分數": "ESG_S",
    # "公司治理構面分數": "ESG_G",
    # "資產總額": "TotalAssets",
    # "ROA－綜合損益": "ROA",
    # "負債比率": "Lev",
    # "營收成長率": "Growth",
    # "Tobins Q (A)": "TobinsQ",
}
df = df.rename(columns=rename_map)

if "Size" not in df.columns and "TotalAssets" in df.columns:
    df["Size"] = np.log(df["TotalAssets"])

# 必要欄位
core_cols = ["stock_id", "year", "Foreign", "ESG_total", "ESG_E", "ESG_S", "ESG_G", "Size", "ROA", "Lev", "Growth", "TobinsQ"]
missing = [c for c in core_cols if c not in df.columns]
if missing:
    raise ValueError(f"缺少欄位：{missing}")

df = df[core_cols + ([c for c in ["industry"] if c in df.columns])].copy()

# ========== 2) Winsorize ==========
def winsorize_series(s: pd.Series, lower=0.01, upper=0.99):
    ql, qh = s.quantile(lower), s.quantile(upper)
    return s.clip(ql, qh)

winsor_vars = ["Foreign", "Size", "ROA", "Lev", "Growth", "TobinsQ", "ESG_total", "ESG_E", "ESG_S", "ESG_G"]
for col in winsor_vars:
    df[col] = winsorize_series(df[col])

# ========== 3) Panel index ==========
df = df.dropna(subset=["Foreign", "ESG_total", "Size"])
df = df.set_index(["stock_id", "year"]).sort_index()

# ========== 4) International-friendly transforms ==========
# (a) ESG lag1：常見做法，用 ESG_{t-1} 解釋 Foreign_t
for col in ["ESG_total", "ESG_E", "ESG_S", "ESG_G"]:
    df[f"{col}_L1"] = df.groupby(level=0)[col].shift(1)

# (b) center Size：交互項/解讀更穩
df["Size_c"] = df["Size"] - df["Size"].mean()

# (c) (可選) 交互項
df["ESGtotal_L1_x_Sizec"] = df["ESG_total_L1"] * df["Size_c"]

# ========== 5) helpers ==========
def add_const(X):
    return sm.add_constant(X, has_constant="add")

results = []

def dump(title, res):
    results.append("=" * 90)
    results.append(title)
    results.append("-" * 90)
    results.append(str(res.summary))
    results.append("\n")

# 共同控制變數
controls = ["Size", "ROA", "Lev", "Growth", "TobinsQ"]

# ========== Model A: Pooled OLS + Year FE (+ Industry FE) ==========
# 這個模型很像很多國際論文的 baseline，會吃到「跨公司」差異，所以較可能正向。
# 注意：PooledOLS 本身不會自動做 year dummies，你要手動加。
dfA = df.reset_index()

# year FE dummies
year_d = pd.get_dummies(dfA["year"], prefix="year", drop_first=True)

# industry FE dummies（如果你有 industry 欄位）
if "industry" in dfA.columns:
    ind_d = pd.get_dummies(dfA["industry"], prefix="ind", drop_first=True)
else:
    ind_d = None

X_cols = ["ESG_total"] + controls
X = dfA[X_cols].copy()
X = pd.concat([X, year_d], axis=1)
if ind_d is not None:
    X = pd.concat([X, ind_d], axis=1)

y = dfA["Foreign"]
X = add_const(X)

# 重新設成 panel index 給 linearmodels，用 clustered by firm
dfA_panel = pd.concat([dfA[["stock_id","year"]], y, X], axis=1).set_index(["stock_id","year"]).sort_index()
yA = dfA_panel["Foreign"]
XA = dfA_panel[X.columns]

resA = PooledOLS(yA, XA).fit(cov_type="clustered", cluster_entity=True)
dump("Model A: Pooled OLS + Year FE (+ Industry FE)  [baseline in many papers]", resA)

# ========== Model B: Fama-MacBeth ==========
# 金融領域常用：每年做一次橫斷面回歸，再把係數取平均（並估計標準誤）
# 注意：FamaMacBeth 需要 panel index 且不要塞 dummy 太爆
dfB = df.dropna(subset=["ESG_total", "Foreign"] + controls).copy()
XB = add_const(dfB[["ESG_total"] + controls])
yB = dfB["Foreign"]
resB = FamaMacBeth(yB, XB).fit()
dump("Model B: Fama-MacBeth (cross-sectional each year, average coefficients)", resB)

# ========== Model C: Between estimator ==========
# 只看「公司平均」差異：外資比較偏好 ESG 高的公司 → 這種模型最容易看到正向
dfC = df.dropna(subset=["ESG_total", "Foreign"] + controls).copy()
XC = add_const(dfC[["ESG_total"] + controls])
yC = dfC["Foreign"]
resC = BetweenOLS(yC, XC).fit()
dump("Model C: BetweenOLS (between-firm differences; often shows positive preference)", resC)

# ========== Model D: Two-way FE (firm + year) + lag ESG ==========
# 比較嚴謹：控制公司不變特質 + 每年共同衝擊；再用 ESG_{t-1} 減少同時性
dfD = df.dropna(subset=["ESG_total_L1", "Foreign"] + controls).copy()
XD = add_const(dfD[["ESG_total_L1"] + controls])
yD = dfD["Foreign"]

resD = PanelOLS(
    yD, XD,
    entity_effects=True,
    time_effects=True,
    drop_absorbed=True
).fit(cov_type="clustered", cluster_entity=True, cluster_time=True)
dump("Model D: Two-way FE (firm+year) + ESG_L1  [more credible identification]", resD)

# ========== (Optional) Model E: Two-way FE + interaction (lag x size centered) ==========
# 你要做 H2 調節就放這個
dfE = df.dropna(subset=["ESG_total_L1", "ESGtotal_L1_x_Sizec", "Foreign"] + controls).copy()
XE = add_const(dfE[["ESG_total_L1", "Size_c", "ESGtotal_L1_x_Sizec", "ROA", "Lev", "Growth", "TobinsQ"]])
yE = dfE["Foreign"]

resE = PanelOLS(
    yE, XE,
    entity_effects=True,
    time_effects=True,
    drop_absorbed=True
).fit(cov_type="clustered", cluster_entity=True, cluster_time=True)
dump("Model E: Two-way FE + lag ESG + centered interaction (H2 style)", resE)

# ========== Output ==========
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    f.write("\n".join(results))

print("Done. Results saved to:", OUTPUT_FILE)
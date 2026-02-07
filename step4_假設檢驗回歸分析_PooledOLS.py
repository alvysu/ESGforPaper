"""
目的：執行假設檢驗的 Panel 回歸分析（Pooled OLS 版本）
- H1: ESG 主效果（整體 ESG 與 E/S/G 構面）
- H2: 規模調節效果（ESG × Size 交互項）
- H3: 小公司 vs 大公司子樣本分析

注意：此版本使用 Pooled OLS，不使用個體固定效果（Entity Effects）和時間固定效果（Time Effects）
"""

import pandas as pd
import numpy as np
from linearmodels.panel import PanelOLS
import statsmodels.api as sm

PANEL_FILE = "panel_外資持股+財務+ESG.csv"
OUTPUT_FILE = "regression_results_pooled_ols.txt"

# === 1. 讀資料 + rename 成統一英文欄位 ===
df = pd.read_csv(PANEL_FILE, encoding="utf-8-sig")

rename_map = {
    "平均外資持股比率(%)": "Foreign",
    # 其他欄位已經是英文名稱，不需要改名：
    # stock_id, year, Size, ROA, Lev, Growth, TobinsQ, TotalAssets
    # ESG_total, ESG_E, ESG_S, ESG_G
}
df = df.rename(columns=rename_map)

# Size 欄位已經存在（在 step2 中已計算為 log(TotalAssets)），不需要再計算
# 但為了安全起見，檢查一下
if "Size" not in df.columns and "TotalAssets" in df.columns:
    df["Size"] = np.log(df["TotalAssets"])

core_cols = [
    "stock_id", "year",
    "Foreign",
    "ESG_total", "ESG_E", "ESG_S", "ESG_G",
    "Size", "ROA", "Lev", "Growth", "TobinsQ"
]

missing = [c for c in core_cols if c not in df.columns]
if missing:
    raise ValueError(f"缺少欄位：{missing}")

df = df[core_cols].copy()

# === 2. Winsorize 極端值 ===
def winsorize_series(s: pd.Series, lower=0.01, upper=0.99):
    """將極端值限制在 1% 和 99% 分位數之間"""
    q_low = s.quantile(lower)
    q_high = s.quantile(upper)
    return s.clip(q_low, q_high)

winsor_vars = ["Foreign", "Size", "ROA", "Lev", "Growth", "TobinsQ"]
for col in winsor_vars:
    df[col] = winsorize_series(df[col])

# === 3. 建交互項 ===
df["ESG_Size"] = df["ESG_total"] * df["Size"]
df["E_Size"] = df["ESG_E"] * df["Size"]
df["S_Size"] = df["ESG_S"] * df["Size"]
df["G_Size"] = df["ESG_G"] * df["Size"]

# === 4. 設定 panel index ===
df = df.dropna(subset=["Foreign"])
df = df.set_index(["stock_id", "year"]).sort_index()

# === 5. 一個共用跑 Pooled OLS 模型的函式 ===
def run_pooled_ols(dep_var, exog_vars, data, add_const=True):
    """
    執行 Pooled OLS 回歸（無固定效果）
    
    參數:
    - dep_var: 依變數名稱
    - exog_vars: 自變數列表
    - data: Panel 資料（已設定 multi-index）
    - add_const: 是否加入常數項
    """
    X = data[exog_vars].copy()
    if add_const:
        X = sm.add_constant(X)
    y = data[dep_var]

    model = PanelOLS(
        y, X,
        entity_effects=False,  # 不使用個體固定效果
        time_effects=False     # 不使用時間固定效果
    )
    res = model.fit(cov_type="clustered", cluster_entity=True)
    return res

results_text = []

def add_result(title, res):
    """將回歸結果加入結果列表"""
    results_text.append("="*80)
    results_text.append(title)
    results_text.append("-"*80)
    results_text.append(str(res.summary))
    results_text.append("\n\n")

# === 6. H1：主效果模型 ===
# H1a: Foreign ~ ESG_total + Size + controls
h1a_vars = ["ESG_total", "Size", "ROA", "Lev", "Growth", "TobinsQ"]
res_h1a = run_pooled_ols("Foreign", h1a_vars, df)
add_result("H1a: ESG_total 主效果（含 Size 與控制變數，Pooled OLS）", res_h1a)

# H1b: Foreign ~ E + S + G + Size + controls
h1b_vars = ["ESG_E", "ESG_S", "ESG_G", "Size", "ROA", "Lev", "Growth", "TobinsQ"]
res_h1b = run_pooled_ols("Foreign", h1b_vars, df)
add_result("H1b: E/S/G 構面主效果（含 Size 與控制變數，Pooled OLS）", res_h1b)

# === 7. H2：規模調節（交互項） ===
# H2a: Foreign ~ ESG_total + Size + ESG_Size + controls
h2a_vars = ["ESG_total", "Size", "ESG_Size", "ROA", "Lev", "Growth", "TobinsQ"]
res_h2a = run_pooled_ols("Foreign", h2a_vars, df)
add_result("H2a: ESG_total × Size 調節效果（Pooled OLS）", res_h2a)

# H2b: Foreign ~ E + S + G + Size + E_Size + S_Size + G_Size + controls
h2b_vars = [
    "ESG_E", "ESG_S", "ESG_G",
    "Size",
    "E_Size", "S_Size", "G_Size",
    "ROA", "Lev", "Growth", "TobinsQ"
]
res_h2b = run_pooled_ols("Foreign", h2b_vars, df)
add_result("H2b: E/S/G × Size 調節效果（Pooled OLS）", res_h2b)

# === 8. H3：小公司 vs 大公司子樣本 ===
size_median = df["Size"].median()
small_df = df[df["Size"] <= size_median]
large_df = df[df["Size"] > size_median]

# 同樣用 E/S/G 主效果模型比較
h3_vars = ["ESG_E", "ESG_S", "ESG_G", "Size", "ROA", "Lev", "Growth", "TobinsQ"]

if len(small_df) > 0:
    res_h3_small = run_pooled_ols("Foreign", h3_vars, small_df)
    add_result(
        f"H3 小型企業子樣本（Size <= median={size_median:.2f}） E/S/G 主效果（Pooled OLS）",
        res_h3_small
    )

if len(large_df) > 0:
    res_h3_large = run_pooled_ols("Foreign", h3_vars, large_df)
    add_result(
        f"H3 大型企業子樣本（Size > median={size_median:.2f}） E/S/G 主效果（Pooled OLS）",
        res_h3_large
    )

# === 9. 輸出結果 ===
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    f.write("\n".join(results_text))

print("✅ 所有模型已完成（Pooled OLS），結果輸出到：", OUTPUT_FILE)

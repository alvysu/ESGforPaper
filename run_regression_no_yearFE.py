
"""
run_regression_no_yearFE.py

說明：
- 使用 linearmodels.PanelOLS 跑「只有公司固定效果（firm FE）、不含年度固定效果」的模型。
- 依 H1 / H2 / H3 設計：
  H1a：Foreign ~ ESG_total + Size + ROA + Lev + Growth + TobinsQ
  H1b：Foreign ~ ESG_E + ESG_S + ESG_G + Size + ROA + Lev + Growth + TobinsQ
  H2a：Foreign ~ ESG_total + Size + ESG_Size + ROA + Lev + Growth + TobinsQ
  H2b：Foreign ~ ESG_E + ESG_S + ESG_G + Size
                    + E_Size + S_Size + G_Size
                    + ROA + Lev + Growth + TobinsQ
  H3 ：以 Size 中位數切分 small / large，分別跑 H1b 的 E/S/G 主效果模型

- 標準誤：cluster by entity（公司層級叢聚）。
"""

import pandas as pd
import numpy as np
from linearmodels.panel import PanelOLS
import statsmodels.api as sm

PANEL_FILE = "panel_外資持股+財務+ESG.csv"
OUTPUT_FILE = "regression_results_no_yearFE.txt"

# === 1. 讀資料 ===
df = pd.read_csv(PANEL_FILE, encoding="utf-8-sig")

# 如果原始欄位不是英文，這裡可以依你的實際欄位名稱改：
rename_map = {
    "平均外資持股比率(%)": "Foreign",
    # "代號": "stock_id",
    # "年": "year",
    # "外資總投資比率%-TSE": "Foreign",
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

# 若只有 TotalAssets，這裡轉成 Size = ln(資產總額)
if "Size" not in df.columns and "TotalAssets" in df.columns:
    df["Size"] = np.log(df["TotalAssets"])

# 必要欄位檢查
core_cols = [
    "stock_id", "year",
    "Foreign",
    "ESG_total", "ESG_E", "ESG_S", "ESG_G",
    "Size", "ROA", "Lev", "Growth", "TobinsQ",
]
missing = [c for c in core_cols if c not in df.columns]
if missing:
    raise ValueError(f"缺少欄位：{missing}")

df = df[core_cols].copy()

# === 2. Winsorize 1% / 99% ===
def winsorize_series(s: pd.Series, lower=0.01, upper=0.99):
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

# === 4. 設定 panel index （公司 × 年度）===
df = df.dropna(subset=["Foreign"])
df = df.set_index(["stock_id", "year"]).sort_index()

# === 5. 固定效果模型（只有 firm FE，不含 year FE）===
def run_fe(dep_var, exog_vars, data, add_const=True):
    """
    只開 entity_effects=True（公司 FE），不加 time_effects。
    標準誤 cluster by entity。
    """
    X = data[exog_vars].copy()
    if add_const:
        X = sm.add_constant(X)
    y = data[dep_var]

    model = PanelOLS(
        y, X,
        entity_effects=True  # 不指定 time_effects，預設 False
    )
    res = model.fit(cov_type="clustered", cluster_entity=True)
    return res

results_text = []

def add_result(title, res):
    results_text.append("=" * 80)
    results_text.append(title)
    results_text.append("-" * 80)
    results_text.append(str(res.summary))
    results_text.append("\n\n")

# === 6. H1：主效果 ===
# H1a: Foreign ~ ESG_total + Size + 控制變數
h1a_vars = ["ESG_total", "Size", "ROA", "Lev", "Growth", "TobinsQ"]
res_h1a = run_fe("Foreign", h1a_vars, df)
add_result("H1a：ESG_total 主效果（firm FE，無 year FE）", res_h1a)

# H1b: Foreign ~ E + S + G + Size + 控制變數
h1b_vars = ["ESG_E", "ESG_S", "ESG_G", "Size", "ROA", "Lev", "Growth", "TobinsQ"]
res_h1b = run_fe("Foreign", h1b_vars, df)
add_result("H1b：E / S / G 主效果（firm FE，無 year FE）", res_h1b)

# === 7. H2：企業規模調節效果 ===
# H2a: Foreign ~ ESG_total + Size + ESG_Size + 控制變數
h2a_vars = ["ESG_total", "Size", "ESG_Size", "ROA", "Lev", "Growth", "TobinsQ"]
res_h2a = run_fe("Foreign", h2a_vars, df)
add_result("H2a：ESG_total × Size 調節效果（firm FE，無 year FE）", res_h2a)

# H2b: Foreign ~ E + S + G + Size + E_Size + S_Size + G_Size + 控制變數
h2b_vars = [
    "ESG_E", "ESG_S", "ESG_G",
    "Size",
    "E_Size", "S_Size", "G_Size",
    "ROA", "Lev", "Growth", "TobinsQ",
]
res_h2b = run_fe("Foreign", h2b_vars, df)
add_result("H2b：E / S / G × Size 調節效果（firm FE，無 year FE）", res_h2b)

# === 8. H3：企業規模異質性（small vs large）===
size_median = df["Size"].median()
small_df = df[df["Size"] <= size_median]
large_df = df[df["Size"] > size_median]

h3_vars = ["ESG_E", "ESG_S", "ESG_G", "Size", "ROA", "Lev", "Growth", "TobinsQ"]

if len(small_df) > 0:
    res_h3_small = run_fe("Foreign", h3_vars, small_df)
    add_result(
        f"H3（Small）：小型企業子樣本（Size ≤ median={size_median:.4f}）E / S / G 主效果（firm FE，無 year FE）",
        res_h3_small
    )

if len(large_df) > 0:
    res_h3_large = run_fe("Foreign", h3_vars, large_df)
    add_result(
        f"H3（Large）：大型企業子樣本（Size > median={size_median:.4f}）E / S / G 主效果（firm FE，無 year FE）",
        res_h3_large
    )

# === 9. 輸出結果 ===
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    f.write("\n".join(results_text))

print("所有模型已完成估計（只有公司固定效果，無年度固定效果）")
print("迴歸結果已輸出到：", OUTPUT_FILE)

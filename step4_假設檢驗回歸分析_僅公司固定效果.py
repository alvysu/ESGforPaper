"""
目的：執行假設檢驗的 Panel 回歸分析
- 使用 PanelOLS + clustered 標準誤
- 只有 entity 固定效果（公司固定效果），沒有 time 固定效果（年度 FE）

假設構面：
- H1：ESG 主效果（不強調 Size 調節）
  - Model H1a：Foreign ~ ESG_total + Size + controls（沒有 ESG×Size）
  - Model H1b：Foreign ~ E + S + G + Size + controls
- H2：Size 調節效果（交互項）
  - Model H2a：Foreign ~ ESG_total + Size + ESG_total×Size + controls
  - Model H2b：Foreign ~ E + S + G + Size + E×Size + S×Size + G×Size + controls
- H3：小公司 vs 大公司 異質性
  - Model H3a / H3b：同樣的 E/S/G 模型，但切成「Size 小於等於中位數」一組、「大於中位數」一組各自跑
"""

import pandas as pd
import numpy as np
from linearmodels.panel import PanelOLS
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

PANEL_FILE = "panel_外資持股+財務+ESG.csv"
OUTPUT_FILE = "regression_results_entity_fe_only.txt"
OUTPUT_CSV = "regression_results_entity_fe_only.csv"

# === 1. 讀資料 + rename 成統一英文欄位 ===
print("=" * 60)
print("步驟 1: 讀取資料")
print("=" * 60)
df = pd.read_csv(PANEL_FILE, encoding="utf-8-sig")

rename_map = {
    "平均外資持股比率(%)": "Foreign",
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
print(f"資料形狀: {df.shape}")

# === 2. Winsorize 極端值 ===
print("\n" + "=" * 60)
print("步驟 2: Winsorize 極端值 (1% / 99%)")
print("=" * 60)

def winsorize_series(s: pd.Series, lower=0.01, upper=0.99):
    """將極端值限制在 1% 和 99% 分位數之間"""
    q_low = s.quantile(lower)
    q_high = s.quantile(upper)
    return s.clip(q_low, q_high)

winsor_vars = ["Foreign", "Size", "ROA", "Lev", "Growth", "TobinsQ"]
for col in winsor_vars:
    if col in df.columns:
        original_min = df[col].min()
        original_max = df[col].max()
        df[col] = winsorize_series(df[col])
        new_min = df[col].min()
        new_max = df[col].max()
        if original_min != new_min or original_max != new_max:
            print(f"  {col}: [{original_min:.4f}, {original_max:.4f}] -> [{new_min:.4f}, {new_max:.4f}]")

# === 3. 建交互項 ===
print("\n" + "=" * 60)
print("步驟 3: 建立交互作用項")
print("=" * 60)
df["ESG_Size"] = df["ESG_total"] * df["Size"]
df["E_Size"] = df["ESG_E"] * df["Size"]
df["S_Size"] = df["ESG_S"] * df["Size"]
df["G_Size"] = df["ESG_G"] * df["Size"]
print("  已建立: ESG_Size, E_Size, S_Size, G_Size")

# === 4. 設定 panel index ===
print("\n" + "=" * 60)
print("步驟 4: 準備 Panel 資料格式")
print("=" * 60)

# 移除依變數缺值
df = df.dropna(subset=["Foreign"])
print(f"移除 Foreign 缺值後筆數: {len(df)}")

# 設定 panel 格式：index = (stock_id, year)
df = df.set_index(["stock_id", "year"]).sort_index()

# 移除所有分析變數的缺值
analysis_vars = ["Foreign", "ESG_total", "ESG_E", "ESG_S", "ESG_G", 
                 "Size", "ROA", "Lev", "Growth", "TobinsQ",
                 "ESG_Size", "E_Size", "S_Size", "G_Size"]
df = df.dropna(subset=analysis_vars)

print(f"最終 Panel 資料:")
print(f"  公司數: {df.index.get_level_values('stock_id').nunique()}")
print(f"  年份數: {df.index.get_level_values('year').nunique()}")
print(f"  總筆數: {len(df)}")

# === 5. 定義回歸函式（只有 entity 固定效果，沒有 time 固定效果） ===
def run_entity_fe_only(dep_var, exog_vars, data, add_const=True):
    """
    執行固定效果 Panel 回歸
    - 只有 entity 固定效果（公司固定效果）
    - 沒有 time 固定效果（年度 FE）
    - 使用 clustered 標準誤
    
    參數:
    - dep_var: 依變數名稱
    - exog_vars: 自變數列表
    - data: Panel 資料（已設定 multi-index）
    - add_const: 是否加入常數項
    """
    # 檢查變數是否存在
    missing_vars = [v for v in exog_vars + [dep_var] if v not in data.columns]
    if missing_vars:
        raise ValueError(f"變數不存在於資料中: {missing_vars}")
    
    # 準備資料（移除缺值）
    model_data = data[[dep_var] + exog_vars].dropna()
    
    if len(model_data) == 0:
        raise ValueError("模型資料為空，請檢查變數和缺值情況")
    
    X = model_data[exog_vars].copy()
    if add_const:
        X = sm.add_constant(X)
    y = model_data[dep_var]

    # PanelOLS: entity_effects=True, time_effects=False
    model = PanelOLS(
        y, X,
        entity_effects=True,   # 個體固定效果（公司固定效果）
        time_effects=False     # 不使用時間固定效果（年度 FE）
    )
    # 使用 clustered 標準誤
    res = model.fit(cov_type="clustered", cluster_entity=True)
    return res, model_data

results_text = []
results_summary = []

def add_result(title, res, model_name, model_vars, data):
    """將回歸結果加入結果列表"""
    results_text.append("=" * 80)
    results_text.append(title)
    results_text.append("-" * 80)
    results_text.append(str(res.summary))
    results_text.append("\n\n")
    
    # 提取係數資訊
    coef = res.params
    pvalues = res.pvalues
    conf_int = res.conf_int()
    
    for var in model_vars + ['const']:
        if var in coef.index:
            results_summary.append({
                'Model': model_name,
                'Variable': var,
                'Coefficient': coef[var],
                'P-value': pvalues[var],
                'Lower_CI': conf_int.loc[var, 0],
                'Upper_CI': conf_int.loc[var, 1],
                'N': len(data),
                'R-squared': res.rsquared,
            })

# === 6. H1：ESG 主效果（不強調 Size 調節） ===
print("\n" + "=" * 60)
print("步驟 5: H1 - ESG 主效果模型")
print("=" * 60)

# H1a: Foreign ~ ESG_total + Size + controls（沒有 ESG×Size）
print("\n執行 Model H1a: Foreign ~ ESG_total + Size + controls...")
h1a_vars = ["ESG_total", "Size", "ROA", "Lev", "Growth", "TobinsQ"]
try:
    res_h1a, data_h1a = run_entity_fe_only("Foreign", h1a_vars, df)
    add_result("H1a: ESG_total 主效果（含 Size 與控制變數，無交互項）", 
               res_h1a, "H1a", h1a_vars, data_h1a)
    print(f"  ✓ Model H1a 完成 (N={len(data_h1a)}, R²={res_h1a.rsquared:.4f})")
except Exception as e:
    print(f"  ✗ Model H1a 失敗: {e}")
    results_text.append(f"Model H1a 執行失敗: {e}\n\n")

# H1b: Foreign ~ E + S + G + Size + controls
print("\n執行 Model H1b: Foreign ~ E + S + G + Size + controls...")
h1b_vars = ["ESG_E", "ESG_S", "ESG_G", "Size", "ROA", "Lev", "Growth", "TobinsQ"]
try:
    res_h1b, data_h1b = run_entity_fe_only("Foreign", h1b_vars, df)
    add_result("H1b: E/S/G 構面主效果（含 Size 與控制變數）", 
               res_h1b, "H1b", h1b_vars, data_h1b)
    print(f"  ✓ Model H1b 完成 (N={len(data_h1b)}, R²={res_h1b.rsquared:.4f})")
except Exception as e:
    print(f"  ✗ Model H1b 失敗: {e}")
    results_text.append(f"Model H1b 執行失敗: {e}\n\n")

# === 7. H2：Size 調節效果（交互項） ===
print("\n" + "=" * 60)
print("步驟 6: H2 - Size 調節效果模型")
print("=" * 60)

# H2a: Foreign ~ ESG_total + Size + ESG_total×Size + controls
print("\n執行 Model H2a: Foreign ~ ESG_total + Size + ESG_total×Size + controls...")
h2a_vars = ["ESG_total", "Size", "ESG_Size", "ROA", "Lev", "Growth", "TobinsQ"]
try:
    res_h2a, data_h2a = run_entity_fe_only("Foreign", h2a_vars, df)
    add_result("H2a: ESG_total × Size 調節效果", 
               res_h2a, "H2a", h2a_vars, data_h2a)
    print(f"  ✓ Model H2a 完成 (N={len(data_h2a)}, R²={res_h2a.rsquared:.4f})")
except Exception as e:
    print(f"  ✗ Model H2a 失敗: {e}")
    results_text.append(f"Model H2a 執行失敗: {e}\n\n")

# H2b: Foreign ~ E + S + G + Size + E×Size + S×Size + G×Size + controls
print("\n執行 Model H2b: Foreign ~ E + S + G + Size + E×Size + S×Size + G×Size + controls...")
h2b_vars = [
    "ESG_E", "ESG_S", "ESG_G",
    "Size",
    "E_Size", "S_Size", "G_Size",
    "ROA", "Lev", "Growth", "TobinsQ"
]
try:
    res_h2b, data_h2b = run_entity_fe_only("Foreign", h2b_vars, df)
    add_result("H2b: E/S/G × Size 調節效果", 
               res_h2b, "H2b", h2b_vars, data_h2b)
    print(f"  ✓ Model H2b 完成 (N={len(data_h2b)}, R²={res_h2b.rsquared:.4f})")
except Exception as e:
    print(f"  ✗ Model H2b 失敗: {e}")
    results_text.append(f"Model H2b 執行失敗: {e}\n\n")

# === 8. H3：小公司 vs 大公司 異質性 ===
print("\n" + "=" * 60)
print("步驟 7: H3 - 小公司 vs 大公司異質性分析")
print("=" * 60)

# 計算 Size 中位數
size_median = df["Size"].median()
print(f"\nSize 中位數: {size_median:.4f}")

# 分成兩組
small_df = df[df["Size"] <= size_median].copy()
large_df = df[df["Size"] > size_median].copy()

print(f"小型企業組（Size <= {size_median:.4f}）: {len(small_df)} 筆")
print(f"大型企業組（Size > {size_median:.4f}）: {len(large_df)} 筆")

# 使用 E/S/G 主效果模型（與 H1b 相同）
h3_vars = ["ESG_E", "ESG_S", "ESG_G", "Size", "ROA", "Lev", "Growth", "TobinsQ"]

# H3a: 小型企業子樣本
if len(small_df) > 0:
    print("\n執行 Model H3a: 小型企業子樣本 E/S/G 主效果...")
    try:
        res_h3a, data_h3a = run_entity_fe_only("Foreign", h3_vars, small_df)
        add_result(
            f"H3a: 小型企業子樣本（Size <= median={size_median:.2f}） E/S/G 主效果",
            res_h3a, "H3a", h3_vars, data_h3a
        )
        print(f"  ✓ Model H3a 完成 (N={len(data_h3a)}, R²={res_h3a.rsquared:.4f})")
    except Exception as e:
        print(f"  ✗ Model H3a 失敗: {e}")
        results_text.append(f"Model H3a 執行失敗: {e}\n\n")
else:
    print("  ⚠ 小型企業組資料不足，跳過 Model H3a")

# H3b: 大型企業子樣本
if len(large_df) > 0:
    print("\n執行 Model H3b: 大型企業子樣本 E/S/G 主效果...")
    try:
        res_h3b, data_h3b = run_entity_fe_only("Foreign", h3_vars, large_df)
        add_result(
            f"H3b: 大型企業子樣本（Size > median={size_median:.2f}） E/S/G 主效果",
            res_h3b, "H3b", h3_vars, data_h3b
        )
        print(f"  ✓ Model H3b 完成 (N={len(data_h3b)}, R²={res_h3b.rsquared:.4f})")
    except Exception as e:
        print(f"  ✗ Model H3b 失敗: {e}")
        results_text.append(f"Model H3b 執行失敗: {e}\n\n")
else:
    print("  ⚠ 大型企業組資料不足，跳過 Model H3b")

# === 9. 輸出結果 ===
print("\n" + "=" * 60)
print("步驟 8: 匯出結果")
print("=" * 60)

# 匯出文字檔（完整摘要）
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    f.write("Panel 迴歸分析結果（僅公司固定效果，無年度固定效果）\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"資料期間: {int(df.index.get_level_values('year').min())} - {int(df.index.get_level_values('year').max())}\n")
    f.write(f"公司數: {df.index.get_level_values('stock_id').nunique()}\n")
    f.write(f"總觀測數: {len(df)}\n")
    f.write(f"\n模型設定:\n")
    f.write(f"  - PanelOLS with Entity Fixed Effects (公司固定效果)\n")
    f.write(f"  - No Time Fixed Effects (無年度固定效果)\n")
    f.write(f"  - Clustered Standard Errors (clustered 標準誤)\n")
    f.write("\n" + "=" * 80 + "\n\n")
    f.write("\n".join(results_text))

print(f"✓ 文字檔已輸出至: {OUTPUT_FILE}")

# 匯出 CSV（係數表格）
if results_summary:
    df_results = pd.DataFrame(results_summary)
    df_results.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(f"✓ CSV 檔已輸出至: {OUTPUT_CSV}")
    print(f"\n結果摘要預覽:")
    print(df_results.head(15))
else:
    print("⚠ 沒有可匯出的結果")

print("\n" + "=" * 60)
print("✅ 所有模型已完成！")
print("=" * 60)
print(f"\n模型清單:")
print(f"  H1a: ESG_total 主效果（無交互項）")
print(f"  H1b: E/S/G 構面主效果")
print(f"  H2a: ESG_total × Size 調節效果")
print(f"  H2b: E/S/G × Size 調節效果")
print(f"  H3a: 小型企業子樣本 E/S/G 主效果")
print(f"  H3b: 大型企業子樣本 E/S/G 主效果")
print("\n所有模型均使用:")
print(f"  - PanelOLS")
print(f"  - Entity Fixed Effects (公司固定效果)")
print(f"  - No Time Fixed Effects (無年度固定效果)")
print(f"  - Clustered Standard Errors (clustered 標準誤)")

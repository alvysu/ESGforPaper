"""
目的：
1. 讀取 panel_外資持股+財務+ESG.csv
2. 確認 panel 結構：公司數、年份、缺值情況
3. 做簡單的 winsorize（1% / 99%）
4. 建立固定效果 (FE) panel regression 模型：
   - Model A：整體 ESG + Size + ESG×Size（H1, H2）
   - Model B：E/S/G 構面主效果
   - Model C：E/S/G × Size 交互作用
5. 匯出結果：txt 和 csv 格式
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

# 檢查 linearmodels 是否已安裝
try:
    from linearmodels.panel import PanelOLS
    HAS_LINEARMODELS = True
except ImportError:
    HAS_LINEARMODELS = False
    print("=" * 60)
    print("⚠ 警告: linearmodels 套件未安裝")
    print("=" * 60)
    print("請執行以下命令安裝:")
    print("  pip install --user linearmodels")
    print("  或")
    print("  conda install -c conda-forge linearmodels")
    print("=" * 60)
    raise ImportError(
        "需要安裝 linearmodels 套件才能執行 Panel 迴歸。\n"
        "請執行: pip install --user linearmodels"
    )

# === 0. 基本設定 ===
PANEL_FILE = "panel_外資持股+財務+ESG.csv"
OUTPUT_SUMMARY = "regression_results.txt"
OUTPUT_CSV = "regression_results.csv"

# === 1. 讀取資料 ===
print("=" * 60)
print("步驟 1: 讀取資料")
print("=" * 60)
df = pd.read_csv(PANEL_FILE, encoding="utf-8-sig")

# 重新命名欄位（統一使用英文名稱）
rename_map = {
    "平均外資持股比率(%)": "Foreign",
}
df = df.rename(columns=rename_map)

# 確認核心欄位存在
core_cols = [
    "stock_id", "year",
    "Foreign",
    "ESG_total", "ESG_E", "ESG_S", "ESG_G",
    "Size", "ROA", "Lev", "Growth", "TobinsQ",
]

print(f"資料形狀: {df.shape}")
print(f"目前欄位: {df.columns.tolist()}")

missing_cols = [c for c in core_cols if c not in df.columns]
if missing_cols:
    raise ValueError(f"下列欄位在資料中找不到：{missing_cols}")

# 只保留會用到的欄位
df = df[core_cols].copy()

# === 2. 基本檢查：有幾家公司、幾年、缺值情況 ===
print("\n" + "=" * 60)
print("步驟 2: 確認 Panel 結構")
print("=" * 60)

print(f"公司數（stock_id 唯一值）: {df['stock_id'].nunique()}")
print(f"年份範圍: {int(df['year'].min())} ~ {int(df['year'].max())}")
print(f"總筆數: {len(df)}")
print(f"\n缺值情況:")
missing_summary = df[core_cols].isnull().sum()
print(missing_summary[missing_summary > 0])

# 檢查每個變數的缺值比例
print(f"\n缺值比例:")
for col in core_cols:
    missing_pct = df[col].isnull().sum() / len(df) * 100
    if missing_pct > 0:
        print(f"  {col}: {missing_pct:.2f}%")

# === 3. 資料清洗：移除依變數缺值 ===
print("\n" + "=" * 60)
print("步驟 3: 資料清洗")
print("=" * 60)

# 至少依變數不能是 NaN
df_clean = df.dropna(subset=["Foreign"]).copy()
print(f"移除 Foreign 缺值後筆數: {len(df_clean)} (原始: {len(df)})")

# === 4. Winsorize 極端值（1% & 99%） ===
print("\n進行 Winsorize (1% / 99%)...")

def winsorize_series(s: pd.Series, lower=0.01, upper=0.99):
    """對數列進行 Winsorize，將極端值限制在分位數範圍內"""
    q_low = s.quantile(lower)
    q_high = s.quantile(upper)
    return s.clip(q_low, q_high)

winsor_vars = ["Foreign", "Size", "ROA", "Lev", "Growth", "TobinsQ"]

for col in winsor_vars:
    if col in df_clean.columns:
        original_min = df_clean[col].min()
        original_max = df_clean[col].max()
        df_clean[col] = winsorize_series(df_clean[col])
        new_min = df_clean[col].min()
        new_max = df_clean[col].max()
        if original_min != new_min or original_max != new_max:
            print(f"  {col}: [{original_min:.4f}, {original_max:.4f}] -> [{new_min:.4f}, {new_max:.4f}]")

# === 5. 建立交互作用項 ===
print("\n建立交互作用項...")
df_clean["ESG_Size"] = df_clean["ESG_total"] * df_clean["Size"]
df_clean["E_Size"] = df_clean["ESG_E"] * df_clean["Size"]
df_clean["S_Size"] = df_clean["ESG_S"] * df_clean["Size"]
df_clean["G_Size"] = df_clean["ESG_G"] * df_clean["Size"]

# === 6. 準備 Panel 資料格式 ===
print("\n準備 Panel 資料格式...")
# 移除所有分析變數的缺值
analysis_vars = ["Foreign", "ESG_total", "ESG_E", "ESG_S", "ESG_G", 
                 "Size", "ROA", "Lev", "Growth", "TobinsQ",
                 "ESG_Size", "E_Size", "S_Size", "G_Size"]

df_panel = df_clean.dropna(subset=analysis_vars).copy()
print(f"移除所有分析變數缺值後筆數: {len(df_panel)} (清洗後: {len(df_clean)})")

# 設定 panel 格式：index = (stock_id, year)
df_panel = df_panel.set_index(["stock_id", "year"]).sort_index()

print(f"最終 Panel 資料:")
print(f"  公司數: {df_panel.index.get_level_values('stock_id').nunique()}")
print(f"  年份數: {df_panel.index.get_level_values('year').nunique()}")
print(f"  總筆數: {len(df_panel)}")

# === 7. 定義迴歸函式 ===
def run_fe_model(dep_var, exog_vars, data, add_const=True, entity_effects=True, time_effects=False):
    """
    執行固定效果 Panel 迴歸
    
    參數:
    - dep_var: 依變數名稱
    - exog_vars: 自變數列表
    - data: Panel 資料（已設定 multi-index）
    - add_const: 是否加入常數項
    - entity_effects: 是否使用個體固定效果
    - time_effects: 是否使用時間固定效果
    """
    # 檢查變數是否存在
    missing_vars = [v for v in exog_vars + [dep_var] if v not in data.columns]
    if missing_vars:
        raise ValueError(f"變數不存在於資料中: {missing_vars}")
    
    # 準備資料（移除缺值）
    model_data = data[[dep_var] + exog_vars].dropna()
    
    if len(model_data) == 0:
        raise ValueError("模型資料為空，請檢查變數和缺值情況")
    
    y = model_data[dep_var]
    X = model_data[exog_vars]
    
    if add_const:
        X = sm.add_constant(X)
    
    # 執行 Panel OLS with Fixed Effects
    model = PanelOLS(y, X, entity_effects=entity_effects, time_effects=time_effects)
    res = model.fit(cov_type="clustered", cluster_entity=True)
    
    return res, model_data

# === 8. 執行迴歸模型 ===
print("\n" + "=" * 60)
print("步驟 4: 執行迴歸模型")
print("=" * 60)

results_text = []
results_summary = []

# === Model A: 整體 ESG + Size + ESG×Size ===
print("\n執行 Model A: 整體 ESG + Size + ESG×Size...")
modelA_vars = ["ESG_total", "Size", "ESG_Size", "ROA", "Lev", "Growth", "TobinsQ"]
try:
    res_A, data_A = run_fe_model("Foreign", modelA_vars, df_panel)
    results_text.append("=" * 60)
    results_text.append("Model A: 整體 ESG + Size + ESG×Size")
    results_text.append("=" * 60)
    results_text.append(str(res_A.summary))
    results_text.append("\n\n")
    
    # 提取係數資訊
    coef_A = res_A.params
    pvalues_A = res_A.pvalues
    conf_int_A = res_A.conf_int()
    
    for var in modelA_vars + ['const']:
        if var in coef_A.index:
            results_summary.append({
                'Model': 'A',
                'Variable': var,
                'Coefficient': coef_A[var],
                'P-value': pvalues_A[var],
                'Lower_CI': conf_int_A.loc[var, 0],
                'Upper_CI': conf_int_A.loc[var, 1],
                'N': len(data_A),
                'R-squared': res_A.rsquared,
            })
    
    print(f"  ✓ Model A 完成 (N={len(data_A)}, R²={res_A.rsquared:.4f})")
except Exception as e:
    print(f"  ✗ Model A 失敗: {e}")
    results_text.append(f"Model A 執行失敗: {e}\n\n")

# === Model B: E/S/G 構面主效果 ===
print("\n執行 Model B: E/S/G 構面主效果...")
modelB_vars = ["ESG_E", "ESG_S", "ESG_G", "Size", "ROA", "Lev", "Growth", "TobinsQ"]
try:
    res_B, data_B = run_fe_model("Foreign", modelB_vars, df_panel)
    results_text.append("=" * 60)
    results_text.append("Model B: E/S/G 構面主效果")
    results_text.append("=" * 60)
    results_text.append(str(res_B.summary))
    results_text.append("\n\n")
    
    # 提取係數資訊
    coef_B = res_B.params
    pvalues_B = res_B.pvalues
    conf_int_B = res_B.conf_int()
    
    for var in modelB_vars + ['const']:
        if var in coef_B.index:
            results_summary.append({
                'Model': 'B',
                'Variable': var,
                'Coefficient': coef_B[var],
                'P-value': pvalues_B[var],
                'Lower_CI': conf_int_B.loc[var, 0],
                'Upper_CI': conf_int_B.loc[var, 1],
                'N': len(data_B),
                'R-squared': res_B.rsquared,
            })
    
    print(f"  ✓ Model B 完成 (N={len(data_B)}, R²={res_B.rsquared:.4f})")
except Exception as e:
    print(f"  ✗ Model B 失敗: {e}")
    results_text.append(f"Model B 執行失敗: {e}\n\n")

# === Model C: E/S/G × Size 交互作用 ===
print("\n執行 Model C: E/S/G × Size 交互作用...")
modelC_vars = [
    "ESG_E", "ESG_S", "ESG_G",
    "Size",
    "E_Size", "S_Size", "G_Size",
    "ROA", "Lev", "Growth", "TobinsQ",
]
try:
    res_C, data_C = run_fe_model("Foreign", modelC_vars, df_panel)
    results_text.append("=" * 60)
    results_text.append("Model C: E/S/G × Size 交互作用")
    results_text.append("=" * 60)
    results_text.append(str(res_C.summary))
    results_text.append("\n\n")
    
    # 提取係數資訊
    coef_C = res_C.params
    pvalues_C = res_C.pvalues
    conf_int_C = res_C.conf_int()
    
    for var in modelC_vars + ['const']:
        if var in coef_C.index:
            results_summary.append({
                'Model': 'C',
                'Variable': var,
                'Coefficient': coef_C[var],
                'P-value': pvalues_C[var],
                'Lower_CI': conf_int_C.loc[var, 0],
                'Upper_CI': conf_int_C.loc[var, 1],
                'N': len(data_C),
                'R-squared': res_C.rsquared,
            })
    
    print(f"  ✓ Model C 完成 (N={len(data_C)}, R²={res_C.rsquared:.4f})")
except Exception as e:
    print(f"  ✗ Model C 失敗: {e}")
    results_text.append(f"Model C 執行失敗: {e}\n\n")

# === 9. 匯出結果 ===
print("\n" + "=" * 60)
print("步驟 5: 匯出結果")
print("=" * 60)

# 匯出文字檔（完整摘要）
with open(OUTPUT_SUMMARY, "w", encoding="utf-8") as f:
    f.write("Panel 迴歸分析結果\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"資料期間: {int(df_panel.index.get_level_values('year').min())} - {int(df_panel.index.get_level_values('year').max())}\n")
    f.write(f"公司數: {df_panel.index.get_level_values('stock_id').nunique()}\n")
    f.write(f"總觀測數: {len(df_panel)}\n")
    f.write("\n" + "=" * 60 + "\n\n")
    f.write("\n".join(results_text))

print(f"✓ 文字檔已輸出至: {OUTPUT_SUMMARY}")

# 匯出 CSV（係數表格）
if results_summary:
    df_results = pd.DataFrame(results_summary)
    df_results.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(f"✓ CSV 檔已輸出至: {OUTPUT_CSV}")
    print(f"\n結果摘要預覽:")
    print(df_results.head(10))
else:
    print("⚠ 沒有可匯出的結果")

print("\n" + "=" * 60)
print("✅ 迴歸分析完成！")
print("=" * 60)

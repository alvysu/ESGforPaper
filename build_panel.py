"""
目的：
把四個 TEJ xlsx 檔：
1. basic_M2300_stocklist.xlsx
2. chip_foreign_TSE_ALL_201601_202301.xlsx
3. ifrs_fin_ALL_2016_2023.xlsx
4. tesg_esg_all_2016_2023.xlsx

合併成一份 panel data：
- 單位：公司 × 年度
- 變數：Foreign, ESG, E/S/G, Size, ROA, Lev, Growth, TobinsQ, 以及交互作用項
"""

import numpy as np
import pandas as pd

# ==== 1. 檔名設定（如有不同路徑在這裡改） ====
basic_path  = "basic_M2300_stocklist.xlsx"
foreign_path = "chip_foreign_TSE_ALL_201601_202301.xlsx"
ifrs_path   = "ifrs_fin_ALL_2016_2023.xlsx"
tesg_path   = "tesg_esg_all_2016_2023.xlsx"

output_panel_path = "panel_M2300_2016_2023.csv"
# 如果檔案被鎖定，可以暫時改用這個檔名：
# output_panel_path = "panel_M2300_2016_2023_new.csv"

# ==== 2. 讀取四個檔案 ====
basic  = pd.read_excel(basic_path)
foreign = pd.read_excel(foreign_path)
ifrs   = pd.read_excel(ifrs_path)
tesg   = pd.read_excel(tesg_path)

# 為了避免中文字當欄位名太難打，把重要欄位都先改成英文欄位名
# --- basic: 電子業公司名單（M2300） ---
basic = basic.rename(columns={
    "代號": "stock_id",
    "名稱": "name",
    "TSE產業名": "tse_industry",
    "TSE舊產業名": "tse_industry_old",
    "上市別": "listed_type",
})

# 統一將 stock_id 轉成字串，避免合併時型態不一致
basic["stock_id"] = basic["stock_id"].astype(str)

basic = basic[["stock_id", "name", "tse_industry", "tse_industry_old", "listed_type"]]

# --- foreign: 外資持股（每日）→ 年度平均 ---
foreign = foreign.rename(columns={
    "代號": "stock_id",
    "名稱": "name",
    "日期": "date",
    "外資總投資股數": "foreign_shares",
    "外資總投資比率%-TSE": "foreign_ratio",
    "總外資市值": "foreign_mkt_value",
    "總外資市值%(TSE,OTC)": "foreign_mkt_value_ratio_TSE_OTC",
    "總外資市值%(TSE+OTC)": "foreign_mkt_value_ratio_all",
})

# 統一將 stock_id 轉成字串
foreign["stock_id"] = foreign["stock_id"].astype(str)

foreign["date"] = pd.to_datetime(foreign["date"], errors="coerce")
foreign = foreign.dropna(subset=["date"])

foreign["year"] = foreign["date"].dt.year

# 先只保留電子業公司
foreign = foreign.merge(basic[["stock_id"]], on="stock_id", how="inner")

# 直接對每個公司每年的所有 foreign_ratio 做平均
# 例如：A公司2023年有10筆資料，就把這10筆加起來除以10
foreign_yearly = (
    foreign
    .groupby(["stock_id", "year"], as_index=False)
    .agg(Foreign=("foreign_ratio", "mean"))
)

# --- ifrs: 財務比率與資產總額 ---
ifrs = ifrs.rename(columns={
    "代號": "stock_id",
    "名稱": "name",
    "年/月": "year_month",
    "Tobins Q": "TobinsQ_raw",
    "Tobins Q (A)": "TobinsQ_A",
    "ROA－綜合損益": "ROA",
    "負債比率": "Lev",
    "營收成長率": "Growth",
    "資產總額": "TotalAssets",
})

# 統一將 stock_id 轉成字串
ifrs["stock_id"] = ifrs["stock_id"].astype(str)

# 從「年/月」取出年度（前四碼），轉成 int
ifrs["year"] = (
    ifrs["year_month"]
    .astype(str)
    .str.slice(0, 4)
    .astype("int64")
)

# 先只保留電子業公司
ifrs = ifrs.merge(basic[["stock_id"]], on="stock_id", how="inner")

# 數值欄位轉成 numeric
for col in ["TobinsQ_raw", "TobinsQ_A", "ROA", "Lev", "Growth", "TotalAssets"]:
    ifrs[col] = pd.to_numeric(ifrs[col], errors="coerce")

# 企業規模 Size = ln(總資產)
ifrs["Size"] = np.log(ifrs["TotalAssets"])

# Tobin's Q 選用 Tobins Q (A)，若為缺值則退而求其次用 Tobins Q
ifrs["TobinsQ"] = ifrs["TobinsQ_A"].fillna(ifrs["TobinsQ_raw"])

ifrs_selected = ifrs[[
    "stock_id", "year", "Size", "ROA", "Lev", "Growth", "TobinsQ"
]]

# --- tesg: ESG 總分 + E/S/G 分數 ---
tesg = tesg.rename(columns={
    "代號": "stock_id",
    "名稱": "name",
    "TESG評等季度": "tesg_quarter",
    "TESG評等公告日": "tesg_announce_date",
    "採用永續報告書年度": "esg_year",
    "採用永續報告書是否驗證": "esg_verified",
    "TESG等級": "TESG_rating",
    "TESG分數": "ESG_total",
    "環境構面分數": "ESG_E",
    "社會構面分數": "ESG_S",
    "公司治理構面分數": "ESG_G",
})

# 統一將 stock_id 轉成字串
tesg["stock_id"] = tesg["stock_id"].astype(str)

# 年度欄位（永續報告書採用年度）轉成數字
tesg["year"] = pd.to_numeric(tesg["esg_year"], errors="coerce")

# 只保留電子業
tesg = tesg.merge(basic[["stock_id"]], on="stock_id", how="inner")

tesg_selected = tesg[[
    "stock_id", "year", "ESG_total", "ESG_E", "ESG_S", "ESG_G"
]]

# ==== 3. 合併成 panel data ====

# 以「外資年度資料」為主表（因為依變數一定要有）
panel = foreign_yearly.copy()

# 把公司基本資料 merge 進來（名稱等）
panel = panel.merge(
    basic[["stock_id", "name", "tse_industry", "tse_industry_old", "listed_type"]],
    on="stock_id",
    how="left"
)

# 合併 IFRS 財務指標
panel = panel.merge(
    ifrs_selected,
    on=["stock_id", "year"],
    how="left"
)

# 合併 TESG ESG 分數
panel = panel.merge(
    tesg_selected,
    on=["stock_id", "year"],
    how="left"
)

# ==== 4. 建立交互作用項 ====
panel["ESG_Size"] = panel["ESG_total"] * panel["Size"]
panel["E_Size"]   = panel["ESG_E"] * panel["Size"]
panel["S_Size"]   = panel["ESG_S"] * panel["Size"]
panel["G_Size"]   = panel["ESG_G"] * panel["Size"]

# ==== 5. 簡單清理：只保留迴歸會用到的欄位 ====
panel_clean = panel[[
    "stock_id", "name", "year",
    "Foreign",
    "ESG_total", "ESG_E", "ESG_S", "ESG_G",
    "Size", "ROA", "Lev", "Growth", "TobinsQ",
    "ESG_Size", "E_Size", "S_Size", "G_Size",
    "tse_industry", "tse_industry_old", "listed_type",
]]

# 可以視需要丟掉 ESG 或 Size 缺失的列（依你後面要不要做缺值處理）
panel_clean = panel_clean.dropna(subset=["Foreign", "ESG_total", "Size"])

# 只保留 tse_industry_old 包含 'M2300' 的資料（確保只保留 M2300 產業）
panel_clean = panel_clean[panel_clean["tse_industry_old"].str.contains("M2300", na=False)]

# ==== 6. 輸出成 CSV ====
panel_clean.to_csv(output_panel_path, index=False, encoding="utf-8-sig")

print("✅ panel data 已輸出：", output_panel_path)
print("筆數：", len(panel_clean))
print(panel_clean.head())

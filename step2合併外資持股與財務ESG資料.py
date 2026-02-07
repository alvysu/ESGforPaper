"""
目的：
1. 讀取「外資持股比率_年度平均.csv」
2. 透過公司和年份合併「ifrs_fin_ALL_2016_2023.xlsx」（只看年份，不管月份）
3. 透過公司id和年份合併「tesg_esg_all_2016_2023.xlsx」
4. 將找不到資料合併的欄位用螢光筆標記（整欄變色）
"""

import pandas as pd
import numpy as np
from openpyxl import load_workbook
from openpyxl.styles import PatternFill
from openpyxl.utils import get_column_letter

# ==== 1. 檔名設定 ====
foreign_path = "外資持股比率_年度平均.csv"
ifrs_path = "ifrs_fin_ALL_2016_2023.xlsx"
tesg_path = "tesg_esg_all_2016_2023.xlsx"
output_path = "外資持股比率_年度平均_合併.xlsx"
output_complete_path = "panel_外資持股+財務+ESG.csv"

# ==== 2. 讀取外資持股資料 ====
print("正在讀取外資持股資料...")
foreign = pd.read_csv(foreign_path, encoding="utf-8-sig")
foreign["stock_id"] = foreign["stock_id"].astype(str)
foreign["year"] = foreign["year"].astype(int)
print(f"外資持股資料筆數：{len(foreign)}")

# ==== 3. 讀取並處理 IFRS 財務資料 ====
print("正在讀取 IFRS 財務資料...")
ifrs = pd.read_excel(ifrs_path)

# 重新命名欄位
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

# 數值欄位轉成 numeric
for col in ["TobinsQ_raw", "TobinsQ_A", "ROA", "Lev", "Growth", "TotalAssets"]:
    ifrs[col] = pd.to_numeric(ifrs[col], errors="coerce")

# 企業規模 Size = ln(總資產)
ifrs["Size"] = np.log(ifrs["TotalAssets"])

# Tobin's Q 選用 Tobins Q (A)，若為缺值則退而求其次用 Tobins Q
ifrs["TobinsQ"] = ifrs["TobinsQ_A"].fillna(ifrs["TobinsQ_raw"])

# 選擇要合併的欄位（按公司和年份分組，如果同一年有多筆，取平均值）
ifrs_grouped = ifrs.groupby(["stock_id", "year"], as_index=False).agg({
    "Size": "mean",
    "ROA": "mean",
    "Lev": "mean",
    "Growth": "mean",
    "TobinsQ": "mean",
    "TotalAssets": "mean",
})

print(f"IFRS 資料筆數（分組後）：{len(ifrs_grouped)}")

# ==== 4. 讀取並處理 TESG ESG 資料 ====
print("正在讀取 TESG ESG 資料...")
tesg = pd.read_excel(tesg_path)

# 重新命名欄位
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

# 選擇要合併的欄位（按公司和年份分組，如果同一年有多筆，取平均值）
tesg_grouped = tesg.groupby(["stock_id", "year"], as_index=False).agg({
    "ESG_total": "mean",
    "ESG_E": "mean",
    "ESG_S": "mean",
    "ESG_G": "mean",
    "TESG_rating": "first",  # 評等取第一個
    "esg_verified": "first",  # 驗證狀態取第一個
})

print(f"TESG 資料筆數（分組後）：{len(tesg_grouped)}")

# ==== 5. 合併資料 ====
print("正在合併資料...")
result = foreign.copy()

# 記錄哪些欄位是從 IFRS 和 TESG 合併進來的
ifrs_columns = ["Size", "ROA", "Lev", "Growth", "TobinsQ", "TotalAssets"]
tesg_columns = ["ESG_total", "ESG_E", "ESG_S", "ESG_G", "TESG_rating", "esg_verified"]

# 合併 IFRS 資料（left join，保留所有外資持股資料）
result = result.merge(
    ifrs_grouped[["stock_id", "year"] + ifrs_columns],
    on=["stock_id", "year"],
    how="left",
    suffixes=("", "_ifrs")
)

# 合併 TESG 資料（left join，保留所有外資持股資料）
result = result.merge(
    tesg_grouped[["stock_id", "year"] + tesg_columns],
    on=["stock_id", "year"],
    how="left",
    suffixes=("", "_tesg")
)

print(f"合併後總筆數：{len(result)}")

# ==== 6. 檢查缺失值並記錄 ====
print("正在檢查缺失值...")
missing_ifrs = result[ifrs_columns].isna().any(axis=1)
missing_tesg = result[tesg_columns].isna().any(axis=1)

print(f"IFRS 資料缺失筆數：{missing_ifrs.sum()}")
print(f"TESG 資料缺失筆數：{missing_tesg.sum()}")

# ==== 7. 輸出到 Excel ====
print("正在輸出到 Excel...")
result.to_excel(output_path, index=False, engine="openpyxl")
print(f"已輸出至：{output_path}")

# ==== 8. 用螢光筆標記缺失資料的整列 ====
print("正在標記缺失資料...")
wb = load_workbook(output_path)
ws = wb.active

# 定義螢光筆顏色（黃色）
highlight_fill = PatternFill(start_color="FFFF00", end_color="FFFF00", fill_type="solid")

# 取得總欄數
max_column = ws.max_column

# 標記 IFRS 資料缺失的整列（整欄變色）
for row_idx in range(2, len(result) + 2):  # 從第2行開始（第1行是標題）
    if missing_ifrs.iloc[row_idx - 2]:  # row_idx - 2 是因為 result 從 0 開始
        # 將整列的所有欄位都標記為黃色
        for col_idx in range(1, max_column + 1):
            ws.cell(row=row_idx, column=col_idx).fill = highlight_fill

# 標記 TESG 資料缺失的整列（整欄變色）
for row_idx in range(2, len(result) + 2):
    if missing_tesg.iloc[row_idx - 2]:
        # 將整列的所有欄位都標記為黃色
        for col_idx in range(1, max_column + 1):
            ws.cell(row=row_idx, column=col_idx).fill = highlight_fill

# 儲存檔案
wb.save(output_path)
print(f"已標記缺失資料並儲存至：{output_path}")

# ==== 9. 輸出完整資料（沒有被標記的資料）到 CSV ====
print("\n正在輸出完整資料（沒有被標記的資料）...")
# 過濾出 IFRS 和 TESG 資料都完整的資料（沒有被螢光筆標註的）
complete_data = result[(~missing_ifrs) & (~missing_tesg)].copy()
complete_data.to_csv(output_complete_path, index=False, encoding="utf-8-sig")
print(f"已輸出完整資料至：{output_complete_path}")
print(f"完整資料筆數：{len(complete_data)}")

# ==== 10. 顯示統計資訊 ====
print("\n=== 合併結果統計 ===")
print(f"總筆數：{len(result)}")
print(f"公司數：{result['stock_id'].nunique()}")
print(f"年份範圍：{result['year'].min()} - {result['year'].max()}")
print(f"\nIFRS 資料完整筆數：{(~missing_ifrs).sum()}")
print(f"IFRS 資料缺失筆數：{missing_ifrs.sum()}")
print(f"TESG 資料完整筆數：{(~missing_tesg).sum()}")
print(f"TESG 資料缺失筆數：{missing_tesg.sum()}")
print(f"\n完整資料（IFRS 和 TESG 都完整）筆數：{len(complete_data)}")
print("\n前5筆資料預覽：")
print(result.head())
print("\n前5筆完整資料預覽：")
print(complete_data.head())

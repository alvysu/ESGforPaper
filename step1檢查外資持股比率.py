"""
目的：
從 chip_foreign_TSE_ALL_201601_202301.xlsx 讀取外資持股數據，
對每個公司每年計算外資投資比率的平均（例如：A公司2023年有10筆，就把這10筆加起來除以10），
並匯出為CSV檔。
"""

import pandas as pd

# ==== 1. 檔名設定 ====
basic_path = "basic_M2300_stocklist.xlsx"
input_path = "chip_foreign_TSE_ALL_201601_202301.xlsx"
output_path = "外資持股比率_年度平均.csv"

# ==== 2. 讀取M2300公司名單 ====
print("正在讀取M2300公司名單...")
basic = pd.read_excel(basic_path)
basic = basic.rename(columns={
    "代號": "stock_id",
    "名稱": "name",
    "TSE產業名": "tse_industry",
    "TSE舊產業名": "tse_industry_old",
    "上市別": "listed_type",
})
basic["stock_id"] = basic["stock_id"].astype(str)
basic = basic[["stock_id"]]

# ==== 3. 讀取外資持股數據 ====
print("正在讀取外資持股數據...")
foreign = pd.read_excel(input_path)

# ==== 4. 重新命名欄位（方便後續處理） ====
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

# ==== 5. 資料清理 ====
# 統一將 stock_id 轉成字串，避免型態不一致
foreign["stock_id"] = foreign["stock_id"].astype(str)

# 將日期轉換為 datetime 格式
foreign["date"] = pd.to_datetime(foreign["date"], errors="coerce")
foreign = foreign.dropna(subset=["date"])

# 從日期中提取年份
foreign["year"] = foreign["date"].dt.year

# 確保外資投資比率是數值型態
foreign["foreign_ratio"] = pd.to_numeric(foreign["foreign_ratio"], errors="coerce")

# 只保留M2300的公司
print("正在過濾M2300公司...")
foreign = foreign.merge(basic[["stock_id"]], on="stock_id", how="inner")
print(f"過濾後剩餘 {len(foreign)} 筆數據")

# ==== 6. 按公司與年份分組，計算平均外資持股比率 ====
print("正在計算各公司每年的平均外資持股比率...")
foreign_yearly = (
    foreign
    .groupby(["stock_id", "name", "year"], as_index=False)
    .agg(
        foreign_ratio_mean=("foreign_ratio", "mean"),  # 平均外資持股比率
        data_count=("foreign_ratio", "count")  # 該年度有多少筆數據
    )
)

# 重新命名欄位，讓輸出更清楚
foreign_yearly = foreign_yearly.rename(columns={
    "foreign_ratio_mean": "平均外資持股比率(%)",
    "data_count": "數據筆數"
})

# 按公司代號和年份排序
foreign_yearly = foreign_yearly.sort_values(["stock_id", "year"])

# ==== 7. 輸出為CSV ====
foreign_yearly.to_csv(output_path, index=False, encoding="utf-8-sig")
print(f"✅ 已成功匯出至：{output_path}")
print(f"總筆數：{len(foreign_yearly)}")
print(f"公司數：{foreign_yearly['stock_id'].nunique()}")
print(f"年份範圍：{foreign_yearly['year'].min()} - {foreign_yearly['year'].max()}")
print("\n前10筆資料預覽：")
print(foreign_yearly.head(10))

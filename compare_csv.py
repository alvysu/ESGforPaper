"""
目的：
比較「外資持股+財務+ESG.csv」和「panel_M2300_2016_2023.csv」的資料一致性
"""

import pandas as pd
import numpy as np

# ==== 1. 讀取兩個檔案 ====
print("正在讀取檔案...")
file1_path = "外資持股+財務+ESG.csv"
file2_path = "panel_M2300_2016_2023.csv"

df1 = pd.read_csv(file1_path, encoding="utf-8-sig")
df2 = pd.read_csv(file2_path, encoding="utf-8-sig")

print(f"檔案1筆數：{len(df1)}")
print(f"檔案2筆數：{len(df2)}")

# ==== 2. 統一欄位名稱以便比較 ====
# 檔案1：平均外資持股比率(%) -> Foreign
# 檔案2：Foreign (已經是這個名稱)

# 建立可比較的資料框
df1_compare = df1.copy()
df1_compare = df1_compare.rename(columns={"平均外資持股比率(%)": "Foreign"})

# 確保 stock_id 和 year 都是相同型態
df1_compare["stock_id"] = df1_compare["stock_id"].astype(str)
df1_compare["year"] = df1_compare["year"].astype(int)
df2["stock_id"] = df2["stock_id"].astype(str)
df2["year"] = df2["year"].astype(int)

# ==== 3. 找出共同的欄位 ====
common_columns = set(df1_compare.columns) & set(df2.columns)
common_columns = common_columns - {"stock_id", "name", "year"}  # 排除識別欄位
common_columns = sorted(list(common_columns))

print(f"\n共同欄位（用於比較）：{common_columns}")

# ==== 4. 合併兩個資料框以便比較 ====
merged = df1_compare[["stock_id", "year"] + common_columns].merge(
    df2[["stock_id", "year"] + common_columns],
    on=["stock_id", "year"],
    how="outer",
    suffixes=("_file1", "_file2"),
    indicator=True
)

print(f"\n合併後總筆數：{len(merged)}")

# ==== 5. 檢查資料存在性差異 ====
print("\n=== 資料存在性差異 ===")
only_in_file1 = merged[merged["_merge"] == "left_only"][["stock_id", "year"]]
only_in_file2 = merged[merged["_merge"] == "right_only"][["stock_id", "year"]]
in_both = merged[merged["_merge"] == "both"]

print(f"只在檔案1中存在的筆數：{len(only_in_file1)}")
print(f"只在檔案2中存在的筆數：{len(only_in_file2)}")
print(f"兩個檔案都存在的筆數：{len(in_both)}")

if len(only_in_file1) > 0:
    print("\n只在檔案1中存在的資料（前10筆）：")
    print(only_in_file1.head(10))

if len(only_in_file2) > 0:
    print("\n只在檔案2中存在的資料（前10筆）：")
    print(only_in_file2.head(10))

# ==== 6. 比較共同存在的資料數值差異 ====
print("\n=== 數值差異檢查 ===")
differences = []

for col in common_columns:
    col1 = f"{col}_file1"
    col2 = f"{col}_file2"
    
    if col1 in merged.columns and col2 in merged.columns:
        # 只比較兩個檔案都存在的資料
        both_data = in_both[[col1, col2]].copy()
        
        # 轉換為數值型態（如果可能）
        for c in [col1, col2]:
            both_data[c] = pd.to_numeric(both_data[c], errors="coerce")
        
        # 找出不一致的資料（考慮浮點數誤差）
        diff_mask = ~np.isclose(both_data[col1], both_data[col2], equal_nan=True, rtol=1e-9)
        diff_count = diff_mask.sum()
        
        if diff_count > 0:
            diff_data = in_both[diff_mask][["stock_id", "year", col1, col2]].copy()
            differences.append({
                "column": col,
                "count": diff_count,
                "data": diff_data
            })
            print(f"\n欄位 '{col}' 有 {diff_count} 筆資料不一致")
            print(f"前5筆不一致的資料：")
            print(diff_data.head())

# ==== 7. 詳細比較報告 ====
print("\n" + "="*60)
print("=== 詳細比較報告 ===")
print("="*60)

if len(differences) == 0:
    print("\n所有共同欄位的數值都一致！")
else:
    print(f"\n發現 {len(differences)} 個欄位有數值差異：")
    for diff in differences:
        print(f"  - {diff['column']}: {diff['count']} 筆不一致")

# ==== 8. 檢查欄位差異 ====
print("\n=== 欄位差異 ===")
file1_only_cols = set(df1_compare.columns) - set(df2.columns)
file2_only_cols = set(df2.columns) - set(df1_compare.columns)

if file1_only_cols:
    print(f"\n只在檔案1中存在的欄位：{sorted(file1_only_cols)}")
if file2_only_cols:
    print(f"\n只在檔案2中存在的欄位：{sorted(file2_only_cols)}")

# ==== 9. 輸出不一致的資料到檔案 ====
if len(differences) > 0:
    output_path = "資料不一致報告.csv"
    all_diffs = []
    
    for diff in differences:
        diff_data = diff["data"].copy()
        diff_data["欄位名稱"] = diff["column"]
        all_diffs.append(diff_data)
    
    if all_diffs:
        combined_diffs = pd.concat(all_diffs, ignore_index=True)
        combined_diffs.to_csv(output_path, index=False, encoding="utf-8-sig")
        print(f"\n已將不一致的資料輸出至：{output_path}")

print("\n比較完成！")

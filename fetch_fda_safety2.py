"""
fetch_fda_safety2.py — FDA drug enforcement (recall) 資料
🔧 FIX: 讀取 API 回傳的 total 筆數，達到上限就提早退出，
        避免一直跑到空回傳才停止（FDA enforcement 約 17,000 筆）
"""
import requests
import json
import time

all_results = []
skip  = 0
limit = 100
target = 25000  # 保留原設定，實際有多少就抓多少

# 先取得總筆數
first = requests.get(
    f"https://api.fda.gov/drug/enforcement.json?limit=1&skip=0"
).json()
api_total = int(first.get("meta", {}).get("results", {}).get("total", 999999))
effective_target = min(target, api_total)
print(f"FDA enforcement 總計 {api_total} 筆，本次目標 {effective_target} 筆")

while len(all_results) < effective_target:
    url = f"https://api.fda.gov/drug/enforcement.json?limit={limit}&skip={skip}"
    res = requests.get(url)
    if res.status_code != 200:
        print(f"停止，狀態碼：{res.status_code}")
        break
    results = res.json().get("results", [])
    if not results:
        print("沒有更多資料")
        break
    all_results.extend(results)
    skip += limit
    print(f"已抓取 {len(all_results)}/{effective_target} 筆...")
    time.sleep(0.3)

with open("fda_safety.json", "w") as f:
    json.dump({"results": all_results}, f)
print(f"完成，共 {len(all_results)} 筆")

#!/usr/bin/env python3
"""抓取台灣在地藥物資料補進 RAG：
1) 健保用藥品項查詢項目檔 CSV（政府資料開放授權，全台健保藥品中英文名/成分/支付價/給付章節）
2) （第二步）用 CSV 裡許可證號去 TFDA 仿單平台抓中文仿單
先執行第一步。
"""
import urllib.request, ssl, csv, os, sys, json, time
ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "rag", "tw_data")
os.makedirs(OUT, exist_ok=True)

# 1) 健保用藥品項 CSV
csv_url = "https://info.nhi.gov.tw/api/iode0000s01/Dataset?rId=A21030000I-E41001-001"
print("下載健保用藥品項 CSV ...", flush=True)
req = urllib.request.Request(csv_url, headers={"User-Agent": "Mozilla/5.0"})
data = urllib.request.urlopen(req, timeout=120, context=ctx).read()
csv_path = os.path.join(OUT, "nhi_drugs.csv")
open(csv_path, "wb").write(data)
print(f"✅ 存至 {csv_path} ({len(data)} bytes)", flush=True)

# 讀取並統計
text = data.decode("utf-8", "ignore")
reader = csv.reader(text.splitlines())
rows = list(reader)
header = rows[0]
print(f"欄位: {header}", flush=True)
print(f"資料筆數: {len(rows)-1}", flush=True)
# 存 metadata
meta = {"file": "nhi_drugs.csv", "rows": len(rows)-1, "header": header}
json.dump(meta, open(os.path.join(OUT, "nhi_meta.json"), "w"), ensure_ascii=False, indent=2)
print("✅ 健保藥品資料就緒", flush=True)

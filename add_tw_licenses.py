#!/usr/bin/env python3
"""第二步：用健保 CSV 的 licId 去 TFDA 藥品許可證系統(lmspiq.fda.gov.tw) 抓
每藥完整資訊 + 仿單內容，補進 RAG。
- 預設只抓 CSV 前 LIMIT 筆唯一藥品（避免 22 萬筆過載），LIMIT 可調
- 含延遲與錯誤跳過，避免被擋
- source = "Taiwan TFDA Drug License"
"""
import csv, os, re, ssl, urllib.request, time, chromadb, sys
from sentence_transformers import SentenceTransformer
from collections import defaultdict

BASE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(BASE, "rag", "tw_data", "nhi_drugs.csv")
OUT = os.path.join(BASE, "rag", "tw_data", "license_pages")
os.makedirs(OUT, exist_ok=True)
client = chromadb.PersistentClient(path=os.path.join(BASE, "chroma_db"))
col = client.get_collection("drugs")
model = SentenceTransformer("BAAI/bge-m3")
ctx = ssl.create_default_context(); ctx.check_hostname=False; ctx.verify_mode=ssl.CERT_NONE

LIMIT = int(sys.argv[1]) if len(sys.argv)>1 else 3000   # 預設抓前 3000 唯一藥品
DELAY = 0.05

def norm(s): return (s or "").strip()
def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent":"Mozilla/5.0"})
    return urllib.request.urlopen(req, timeout=30, context=ctx).read().decode("utf-8","ignore")

# 收集唯一 licId（去重）
seen=set(); lic_ids=[]
with open(CSV, encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        link = norm(row.get("藥品代碼超連結"))
        m = re.search(r"licId=([\w]+)", link)
        if m:
            lid = m.group(1)
            if lid not in seen:
                seen.add(lid); lic_ids.append(lid)
        if len(lic_ids) >= LIMIT:
            break
print(f"收集到 {len(lic_ids)} 個 licId（上限 {LIMIT}）", flush=True)

added=0; docs=[]; ids=[]; metas=[]; seq=0
for lid in lic_ids:
    try:
        url=f"https://lmspiq.fda.gov.tw/web/DRPIQ/DRPIQ1000Result?licId={lid}"
        html=fetch(url)
        # 取主要文字區（去 script/style）
        body=re.sub(r"(?is)<(script|style).*?</\1>","",html)
        txt=re.sub(r"(?is)<[^>]+>"," ",body)
        txt=re.sub(r"&[a-z]+;"," ",txt); txt=re.sub(r"\s+"," ",txt).strip()
        if len(txt)<200:
            continue
        # 找仿單連結（如有）
        sm=re.search(r"(https?://[^\"']*im_detail[^\"']*|/web/[^\"']*Insert[^\"']*)", html)
        # 組知識條目
        text=f"[台灣藥品許可證 {lid}]\n{txt[:1500]}\n"
        if sm: text+=f"仿單連結：{sm.group(1)}\n"
        gid=f"tfd_{seq}"; seq+=1
        ids.append(f"{gid}::0"); docs.append(text[:1600])
        metas.append({"source":"Taiwan TFDA Drug License","drug_name":lid,"guideline_cat":"taiwan_tfda"})
        if len(docs)>=500:
            col.add(documents=docs,ids=ids,metadatas=metas,embeddings=model.encode(docs).tolist())
            added+=len(docs); docs=[]; ids=[]; metas=[]
            print(f"已寫入 {added} 段", flush=True)
    except Exception as e:
        continue
    time.sleep(DELAY)
if docs:
    col.add(documents=docs,ids=ids,metadatas=metas,embeddings=model.encode(docs).tolist())
    added+=len(docs)
print(f"\nDONE 共補入 {added} 段 TFDA 藥品許可證資料", flush=True)
print(f"ChromaDB 現有 {col.count()} 筆", flush=True)

#!/usr/bin/env python3
"""將健保用藥品項 CSV 轉成 RAG 知識條目並補進 ChromaDB。
- 去重：同 (藥品中文名稱, 成分, ATC代碼) 合併為一筆（不同廠牌/支付價併入）
- 每筆文字：藥品中英名/成分/劑型/ATC/藥品分類/給付規定章節
- source = "Taiwan NHI Drug Formulary"
"""
import csv, os, re, json, chromadb
from sentence_transformers import SentenceTransformer
from collections import defaultdict

BASE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(BASE, "rag", "tw_data", "nhi_drugs.csv")
client = chromadb.PersistentClient(path=os.path.join(BASE, "chroma_db"))
col = client.get_collection("drugs")
model = SentenceTransformer("BAAI/bge-m3")

def norm(s):
    return (s or "").strip()

# 讀 CSV，去重
print("解析 CSV ...", flush=True)
groups = defaultdict(list)
with open(CSV, encoding="utf-8-sig") as f:
    r = csv.DictReader(f)
    for row in r:
        cn = norm(row.get("藥品中文名稱"))
        ing = norm(row.get("成分"))
        atc = norm(row.get("ATC代碼"))
        key = (cn, ing, atc)
        groups[key].append(row)

print(f"唯一藥品組數: {len(groups)}", flush=True)

CHUNK, OVER = 900, 120
def chunks(text):
    text = re.sub(r"\s+", " ", text).strip()
    out, i = [], 0
    while i < len(text):
        seg = text[i:i+CHUNK].strip()
        if seg:
            out.append(seg)
        if i+CHUNK >= len(text):
            break
        i += CHUNK - OVER
    return out

added = 0
docs, ids, metas = [], [], []
seq = 0
batch = 0
CKPT = os.path.join(BASE, "rag", "tw_data", "tw_ckpt.txt")
# 斷點續跑：手動指定起始組（已寫入約 19957 組，從 20000 接續）
start_from = 20000
if os.path.exists(CKPT):
    start_from = int(open(CKPT).read().strip() or 0)
    print(f"續跑：跳過前 {start_from} 組", flush=True)

# 轉成可索引的 group 列表
group_items = list(groups.items())
for gi in range(start_from, len(group_items)):
    (cn, ing, atc), rows = group_items[gi]
    # 取代表性資訊
    r0 = rows[0]
    en = norm(r0.get("藥品英文名稱"))
    form = norm(r0.get("劑型"))
    cat = norm(r0.get("藥品分類"))
    grp = norm(r0.get("分類分組名稱"))
    ch = norm(r0.get("給付規定章節"))
    ch_link = norm(r0.get("給付規定章節連結"))
    prices = sorted(set(norm(x.get("支付價")) for x in rows if norm(x.get("支付價"))))
    makers = sorted(set(norm(x.get("藥商")) for x in rows if norm(x.get("藥商"))))[:5]
    text = f"台灣健保藥品：{cn}（{en}）\n"
    text += f"成分：{ing}\n" if ing else ""
    text += f"劑型：{form}\n" if form else ""
    text += f"ATC代碼：{atc}\n" if atc else ""
    text += f"藥品分類：{cat} / {grp}\n" if cat else ""
    text += f"健保給付規定章節：{ch}\n" if ch else ""
    if ch_link:
        text += f"給付規定詳細連結：{ch_link}\n"
    if prices:
        text += f"健保支付價（部分廠牌）：{', '.join(prices[:5])} 元\n"
    if makers:
        text += f"主要指標藥商：{', '.join(makers)}\n"
    chs = chunks(text)
    if not chs:
        continue
    for i, c in enumerate(chs):
        gid = f"twb_{gi}"
        ids.append(f"{gid}::{i}")
        docs.append(c)
        metas.append({"source": "Taiwan NHI Drug Formulary", "drug_name": cn or en,
                      "atc": atc, "guideline_cat": "taiwan_nhi"})
    batch += 1
    if len(docs) >= 2000:
        try:
            col.add(documents=docs, ids=ids, metadatas=metas, embeddings=model.encode(docs).tolist())
            added += len(docs)
        except Exception as e:
            print(f"⚠️ 批次寫入跳過（可能重複）: {str(e)[:80]}", flush=True)
        open(CKPT, "w").write(str(gi+1))
        print(f"批次寫入 {len(docs)} 段（累計 {added}），處理 {gi+1} 組", flush=True)
        docs, ids, metas = [], [], []

if docs:
    col.add(documents=docs, ids=ids, metadatas=metas, embeddings=model.encode(docs).tolist())
    added += len(docs)

print(f"\nDONE 共補入 {added} 段台灣健保藥品知識（{len(groups)} 唯一藥品組）", flush=True)
print(f"ChromaDB 現有 {col.count()} 筆", flush=True)

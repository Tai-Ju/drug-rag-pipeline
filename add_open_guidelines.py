#!/usr/bin/env python3
"""將 rag/guideline_texts/*.md 切塊補進 ChromaDB drugs collection。
source = "Clinical Guideline (open)" 以區分原有 FDA/PubMed。
id = og::{檔名}::{chunk_idx}（去重）。
切塊：~900 字 / overlap 120。"""
import os, re, chromadb, sys
from sentence_transformers import SentenceTransformer

BASE = os.path.dirname(os.path.abspath(__file__))
TXT = os.path.join(BASE, "rag", "guideline_texts")
client = chromadb.PersistentClient(path=os.path.join(BASE, "chroma_db"))
col = client.get_collection("drugs")
model = SentenceTransformer("BAAI/bge-m3")  # 與 app.py 同模型（1024 維）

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
print(f"讀取 {TXT}", flush=True)
for fn in sorted(os.listdir(TXT)):
    if not fn.endswith(".md"):
        continue
    gid = fn[:-3]
    raw = open(os.path.join(TXT, fn), encoding="utf-8").read()
    m = re.search(r"來源: (\S+) \| (.+?) \((\d{4})\)", raw)
    cat = m.group(1) if m else "?"
    name = m.group(2) if m else gid
    body = re.sub(r"^#.*?(?=\n\n)", "", raw, flags=re.DOTALL).strip()
    body = re.sub(r"^來源:.*\n原URL:.*\n\n---\n\n", "", body)
    chs = chunks(body)
    if not chs:
        print(f"skip {gid} 無內容", flush=True)
        continue
    docs, ids, metas = [], [], []
    for i, c in enumerate(chs):
        docs.append(c)
        ids.append(f"og::{gid}::{i}")
        metas.append({"source": "Clinical Guideline (open)", "drug_name": name,
                      "guideline_id": gid, "guideline_cat": cat})
    col.add(documents=docs, ids=ids, metadatas=metas,
            embeddings=model.encode(docs).tolist())
    added += len(docs)
    print(f"ok {name} ({gid}) {len(docs)} 段", flush=True)

print(f"\nDONE 共補入 {added} 段開放授權指引", flush=True)
print(f"ChromaDB 現有 {col.count()} 筆", flush=True)

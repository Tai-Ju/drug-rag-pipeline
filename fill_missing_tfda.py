#!/usr/bin/env python3
"""
補回 3,103 段 TFDA 仿單索引（備份索引損毀時向量遺失，需重新嵌入）。
用法：先關掉 app.py 與其他會寫入 chroma_db 的程式，再執行  python fill_missing_tfda.py
可重複執行，已補過的會自動跳過。
"""
import json, sys
import numpy as np
import chromadb
from sentence_transformers import SentenceTransformer

data = json.load(open("rag/tw_data/tfda_missing_chunks.json", encoding="utf-8"))
col = chromadb.PersistentClient(path="./chroma_db").get_collection("drugs")
model = SentenceTransformer("BAAI/bge-m3")

# 先確認這台機器算出的向量與資料庫裡既有的一致，不一致就不寫入
ref = data["ref"]
got = model.encode([r["doc"] for r in ref])
cos = [float(np.dot(g, r["vec"]) / (np.linalg.norm(g) * np.linalg.norm(r["vec"]))) for g, r in zip(got, ref)]
print(f"向量一致性檢查：最低 cosine = {min(cos):.4f}")
if min(cos) < 0.995:
    sys.exit("❌ 嵌入結果與資料庫既有向量不一致，已停止，未寫入任何資料。")

items = data["missing"]
exist = set()
for i in range(0, len(items), 500):
    exist.update(col.get(ids=[x["id"] for x in items[i:i + 500]], include=[])["ids"])
todo = [x for x in items if x["id"] not in exist]
print(f"待補 {len(todo)} 段（已存在 {len(exist)} 段），目前資料庫 {col.count()} 筆")
for i in range(0, len(todo), 200):
    b = todo[i:i + 200]
    col.add(ids=[x["id"] for x in b], documents=[x["doc"] for x in b],
            metadatas=[x["meta"] for x in b],
            embeddings=model.encode([x["doc"] for x in b]).tolist())
    print(f"  {min(i + 200, len(todo))}/{len(todo)}")
print(f"✅ 完成，資料庫現有 {col.count()} 筆")

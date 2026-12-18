#!/usr/bin/env python3
import chromadb, re
from sentence_transformers import SentenceTransformer
c = chromadb.PersistentClient(path="chroma_db")
col = c.get_collection("drugs")
model = SentenceTransformer("BAAI/bge-m3")
for q in ["metformin 健保給付", "高血壓藥物 台灣適應症", "warfarin 健保支付價"]:
    v = model.encode([q]).tolist()
    res = col.query(query_embeddings=v, n_results=3, where={"source": {"$in": ["Taiwan NHI Drug Formulary", "Taiwan TFDA Drug License"]}})
    print(f"\n問題：{q}")
    for d, m in zip(res['documents'][0], res['metadatas'][0]):
        print(f"  [{m['source']}] {m['drug_name']}: {d[:90]}")

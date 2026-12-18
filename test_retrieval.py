#!/usr/bin/env python3
"""獨立檢索測試：bge-m3 跨語 + BM25 + RRF，不載 medgemma"""
import time, re, chromadb
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

CHROMA = "./chroma_db"
print("⏳ 載入 ChromaDB + bge-m3...")
client = chromadb.PersistentClient(path=CHROMA)
col = client.get_collection("drugs")
model = SentenceTransformer('BAAI/bge-m3')
print(f"✅ 共 {col.count()} 筆")

print("⏳ 建 BM25 索引...")
_all = col.get(include=["documents"])
CORPUS, IDS = _all["documents"], _all["ids"]
_tok = lambda t: re.findall(r"[a-zA-Z0-9]+", (t or "").lower())
BM25 = BM25Okapi([_tok(d) for d in CORPUS])
print("✅ BM25 完成")

def rrf(lists, k=60):
    s = {}
    for ranks in lists:
        for i, d in enumerate(ranks):
            s[d] = s.get(d, 0.0) + 1.0/(k+i+1)
    return sorted(s.items(), key=lambda x:-x[1])

def retrieve(q, top_k=6):
    qv = model.encode([q]).tolist()
    d = col.query(query_embeddings=qv, n_results=top_k*3)
    dense_ids = d['ids'][0]
    # BM25：中文查詢先翻英文關鍵字再稀疏檢索（補強專有名詞）
    q_en = q
    try:
        import ollama
        q_en = ollama.chat(model='llama3', messages=[
            {'role':'user','content':f"Translate this medical query to English keywords (max 6 words): {q}"}])['message']['content']
    except Exception:
        pass
    bm = _tok(q_en)
    sc = BM25.get_scores(bm)
    top_bm = sorted(range(len(sc)), key=lambda i:-sc[i])[:top_k*3]
    sparse_ids = [IDS[i] for i in top_bm]
    fused = rrf([dense_ids, sparse_ids])[:top_k]
    ids = [x[0] for x in fused]
    res = col.get(ids=ids, include=["documents", "metadatas"])
    out = []
    for doc, meta in zip(res['documents'], res['metadatas']):
        out.append((meta['source'], doc.strip().split('\n')[0][:90]))
    return out, q_en

qs = [
    "懷孕婦女可以用什麼降血壓藥？哪些藥要避免？",
    "warfarin 和 aspirin 一起吃有什麼交互作用？",
    "糖尿病腎病變病人用什麼藥控制血糖比較安全？",
]
for q in qs:
    t0 = time.time()
    hits, q_en = retrieve(q)
    print("="*70)
    print(f"問題：{q}  ({time.time()-t0:.2f}s)")
    print(f"英文關鍵字：{q_en}")
    for i, (src, head) in enumerate(hits, 1):
        print(f"  [{i}] ({src}) {head}")
    print()

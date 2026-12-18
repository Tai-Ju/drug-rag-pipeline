#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FDA 藥品標籤重建・第二步：嵌入並寫入資料庫，再移除舊的截斷版片段（論文 3.3.5–3.3.8）。

用法（先關掉 app.py 與任何會寫入 chroma_db 的程式）：
    python rebuild_fda_labels.py
可中斷後重跑，已寫入的片段會自動跳過。開始前會先把 chroma_db 備份成 chroma_db_before_fda_rebuild。
"""
import json, os, shutil, sys, time
from collections import Counter
import numpy as np
import chromadb
from sentence_transformers import SentenceTransformer

DB, BACKUP = os.getenv("DRUGRAG_CHROMA", "./chroma_db"), "./chroma_db_before_fda_rebuild"
CHUNKS, LOG = "rag/fda_labels/chunks.jsonl", "rag/fda_labels/build_log.json"
REF = "rag/tw_data/tfda_missing_chunks.json"
LIMIT = int(os.getenv("RAG_FDA_LIMIT", "0"))          # 測試用：只處理前 N 筆
ENCODE_BATCH, ADD_BATCH = 32, 256

items = [json.loads(l) for l in open(CHUNKS, encoding="utf-8")]
if LIMIT: items = items[:LIMIT]
print(f"新片段 {len(items)} 筆")

if not os.path.exists(BACKUP) and not os.getenv("RAG_FDA_NO_BACKUP"):
    print("⏳ 備份目前的資料庫...")
    shutil.copytree(DB, BACKUP)
    print(f"✅ 已備份到 {BACKUP}")

col = chromadb.PersistentClient(path=DB).get_collection("drugs")
before = col.count()
model = SentenceTransformer("BAAI/bge-m3")

# 先確認這台機器算出的向量與資料庫既有向量一致，不一致就不寫入
if os.path.exists(REF):
    ref = json.load(open(REF, encoding="utf-8"))["ref"]
    got = model.encode([r["doc"] for r in ref])
    cos = [float(np.dot(g, r["vec"]) / (np.linalg.norm(g) * np.linalg.norm(r["vec"]))) for g, r in zip(got, ref)]
    print(f"向量一致性檢查：最低 cosine = {min(cos):.4f}")
    if min(cos) < 0.995 and not os.getenv("RAG_FDA_SKIP_CHECK"):
        sys.exit("❌ 嵌入結果與資料庫既有向量不一致，已停止，未寫入任何資料。")

# 1) 寫入新片段（已存在的跳過）
exist = set()
for i in range(0, len(items), 2000):
    exist.update(col.get(ids=[x["id"] for x in items[i:i + 2000]], include=[])["ids"])
todo = [x for x in items if x["id"] not in exist]
print(f"待寫入 {len(todo)} 筆（已存在 {len(exist)} 筆）")
t0 = time.time()
for i in range(0, len(todo), ADD_BATCH):
    b = todo[i:i + ADD_BATCH]
    vec = model.encode([x["text"] for x in b], batch_size=ENCODE_BATCH)
    col.add(ids=[x["id"] for x in b], documents=[x["text"] for x in b],
            metadatas=[x["meta"] for x in b], embeddings=np.asarray(vec).tolist())
    done = min(i + ADD_BATCH, len(todo))
    if done % (ADD_BATCH * 10) == 0 or done == len(todo):
        el = time.time() - t0
        print(f"  {done}/{len(todo)}（{el/60:.1f} 分，預估剩 {(len(todo)-done) * el / max(done,1) / 60:.1f} 分）", flush=True)

# 2) 確認新片段全部寫入後，才移除舊的截斷版 FDA 標籤片段
have = 0
for i in range(0, len(items), 2000):
    have += len(col.get(ids=[x["id"] for x in items[i:i + 2000]], include=[])["ids"])
if have != len(items):
    sys.exit(f"❌ 新片段只寫入 {have}/{len(items)} 筆，尚未移除舊片段；請重跑一次。")
if LIMIT:
    print("（測試模式：不移除舊片段）"); old = []
else:
    old = [i for i in col.get(where={"source": "FDA Label"}, include=[])["ids"] if not i.startswith("fda::")]
print(f"移除舊版 FDA 標籤片段 {len(old)} 筆...")
for i in range(0, len(old), 1000):
    col.delete(ids=old[i:i + 1000])

# 3) 筆數核對（3.3.8、3.3.11）
after = col.count()
by_src = Counter()
for off in range(0, after, 5000):
    for m in col.get(include=["metadatas"], limit=5000, offset=off)["metadatas"]:
        by_src[m.get("source", "")] += 1
log = json.load(open(LOG, encoding="utf-8")) if os.path.exists(LOG) else {}
log["database"] = {"updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "total_before": before, "total_after": after,
                   "old_fda_chunks_removed": len(old), "new_fda_chunks": len(items), "chunks_by_source": dict(by_src.most_common())}
if not LIMIT:
    json.dump(log, open(LOG, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"\n✅ 完成：資料庫 {before} → {after} 筆")
for s, n in by_src.most_common(): print(f"   {s}: {n}")

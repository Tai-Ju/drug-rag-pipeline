#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
檢索調校用：對非正式案例（cases/cases_dev.json）記錄多種查詢寫法的候選名單，
之後離線比較各種融合組合的命中率，再決定正式設定。不寫入資料庫、不影響正式實驗。
用法：python retrieval_sweep.py
"""
import json, os, time
import numpy as np
import experiment_config as C
import rag_core as R

N = 50
cases = json.load(open("cases/cases_dev.json", encoding="utf-8"))
S = R.init()
POS_EN = "indications dosage administration"
NEG_EN = "contraindications warnings drug interactions"
out = {}
for c in cases:
    t0 = time.time()
    full, ques = R.case_query(c), c["question"]
    kw = R.english_keywords(full)
    texts = {
        "full": full, "full_pos": f"{full} {C.POS_TERMS}", "full_neg": f"{full} {C.NEG_TERMS}",
        "ques": ques, "ques_pos": f"{ques} {C.POS_TERMS}", "ques_neg": f"{ques} {C.NEG_TERMS}",
        "kw": kw, "kw_pos": f"{kw} {POS_EN}", "kw_neg": f"{kw} {NEG_EN}",
    }
    lists = {}
    vecs = R.embed(list(texts.values()))
    for (name, _), v in zip(texts.items(), vecs):
        lists[f"dense_{name}"] = S["col"].query(query_embeddings=[np.asarray(v).tolist()], n_results=N)["ids"][0]
    def bm(tokens): return [S["ids"][i] for i in S["bm25"].top(tokens, N)]
    en = lambda t: [x for x in R.tokenize(t) if x.isascii() and not x.isdigit()]
    zh = lambda t: [x for x in R.tokenize(t) if not x.isascii()]
    lists["bm25en_full"]     = bm(en(full) + en(kw))
    lists["bm25en_full_pos"] = bm(en(full) + en(kw) + en(POS_EN))
    lists["bm25en_full_neg"] = bm(en(full) + en(kw) + en(NEG_EN))
    lists["bm25en_kw"]       = bm(en(kw))
    lists["bm25en_kw_pos"]   = bm(en(kw) + en(POS_EN))
    lists["bm25en_kw_neg"]   = bm(en(kw) + en(NEG_EN))
    lists["bm25zh_full"]     = bm(zh(full))
    lists["bm25zh_ques"]     = bm(zh(ques))
    out[c["id"]] = {"keywords": kw, "texts": texts, "lists": lists}
    print(f"{c['id']}：{time.time() - t0:.1f} 秒｜關鍵詞：{kw}")
os.makedirs("runs/retrieval_dev", exist_ok=True)
json.dump(out, open("runs/retrieval_dev/sweep.json", "w", encoding="utf-8"), ensure_ascii=False)
print("✅ 已存成 runs/retrieval_dev/sweep.json")

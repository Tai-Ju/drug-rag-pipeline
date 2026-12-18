# -*- coding: utf-8 -*-
"""
DrugRAG 共用核心：查詢處理、混合式檢索、提示詞組合、模型生成。
app.py（展示介面）與 run_experiment.py（正式實驗）都呼叫這裡，確保兩邊是同一套流程。
各段落標註對應的論文章節。
"""
import os, re, time, json, array, math, threading
from collections import Counter
import numpy as np
import experiment_config as C

try:
    import jieba
    jieba.setLogLevel(60)
except Exception:
    jieba = None

_S = {}          # 啟動後載入的資源（資料庫、嵌入模型、BM25 索引）

# ════════════════════════════════════════════════════════════════════════════
# 斷詞與 BM25（3.3.9，式 3-2）
# ════════════════════════════════════════════════════════════════════════════
_RE_EN  = re.compile(r"[a-z0-9]+")
_RE_CJK = re.compile(r"[一-鿿]+")

def tokenize(text):
    """英數字詞 + 中文字元 bigram（有裝 jieba 時再加 jieba 詞）。"""
    t = (text or "").lower()
    toks = _RE_EN.findall(t)
    for run in _RE_CJK.findall(t):
        if len(run) == 1:
            toks.append(run)
        toks.extend(run[i:i + 2] for i in range(len(run) - 1))
        if jieba is not None:
            toks.extend(w for w in jieba.cut_for_search(run) if len(w) > 2)
    return toks


class BM25Index:
    """倒排索引版 BM25。IDF 採 ln((N−n+0.5)/(n+0.5)+1)，其餘同式 (3-2)。"""
    def __init__(self, docs, k1=C.BM25_K1, b=C.BM25_B):
        self.k1, self.b, self.N = k1, b, len(docs)
        vocab = {}
        tok_ids, doc_ids, tfs = array.array("I"), array.array("I"), array.array("H")
        dl = np.zeros(self.N, dtype=np.float32)
        for i, d in enumerate(docs):
            cnt = Counter(tokenize(d))
            dl[i] = sum(cnt.values())
            for tok, tf in cnt.items():
                tok_ids.append(vocab.setdefault(tok, len(vocab)))
                doc_ids.append(i)
                tfs.append(min(tf, 65535))
        tok_ids = np.frombuffer(tok_ids, dtype=np.uint32)
        order = np.argsort(tok_ids, kind="stable")
        self.post_doc = np.frombuffer(doc_ids, dtype=np.uint32)[order]
        self.post_tf  = np.frombuffer(tfs, dtype=np.uint16)[order].astype(np.float32)
        counts = np.bincount(tok_ids, minlength=len(vocab))
        self.start = np.concatenate([[0], np.cumsum(counts)])
        self.vocab = vocab
        self.norm = k1 * (1 - b + b * dl / max(float(dl.mean()), 1e-9))   # k1·(1−b+b·|d|/avgdl)

    def scores(self, query_tokens):
        s = np.zeros(self.N, dtype=np.float32)
        for tok, qf in Counter(query_tokens).items():
            tid = self.vocab.get(tok)
            if tid is None:
                continue
            a, z = self.start[tid], self.start[tid + 1]
            docs, tf = self.post_doc[a:z], self.post_tf[a:z]
            n = z - a
            idf = math.log((self.N - n + 0.5) / (n + 0.5) + 1.0)
            s[docs] += idf * tf * (self.k1 + 1) / (tf + self.norm[docs])
        return s

    def top(self, query_tokens, n):
        s = self.scores(query_tokens)
        if not s.any():
            return []
        idx = np.argpartition(-s, min(n, self.N - 1))[:n]
        idx = idx[np.argsort(-s[idx], kind="stable")]
        return [int(i) for i in idx if s[i] > 0]


def rrf(rank_lists, k=C.RRF_K):
    """倒數排名融合，式 (3-3)。"""
    score = {}
    for ranks in rank_lists:
        for i, doc_id in enumerate(ranks):
            score[doc_id] = score.get(doc_id, 0.0) + 1.0 / (k + i + 1)
    return sorted(score.items(), key=lambda x: (-x[1], x[0]))


# ════════════════════════════════════════════════════════════════════════════
# 初始化
# ════════════════════════════════════════════════════════════════════════════
def init(verbose=True):
    if _S:
        return _S
    import chromadb
    from sentence_transformers import SentenceTransformer
    log = print if verbose else (lambda *a, **k: None)
    log("⏳ 載入資料庫...")
    col = chromadb.PersistentClient(path=C.CHROMA_PATH).get_collection(C.COLLECTION)
    total = col.count()
    ids, docs = [], []
    for off in range(0, total, 5000):
        part = col.get(include=["documents"], limit=5000, offset=off)
        ids.extend(part["ids"]); docs.extend(part["documents"])
    log(f"✅ 資料庫載入完成，共 {total} 筆")
    log("⏳ 建立 BM25 索引...")
    t0 = time.time()
    bm25 = BM25Index(docs)
    log(f"✅ BM25 索引完成（{time.time() - t0:.0f} 秒；jieba：{'有' if jieba else '無，使用 bigram'}）")
    embedder = SentenceTransformer(C.EMBED_MODEL)
    _S.update(col=col, ids=ids, bm25=bm25, embedder=embedder, total=total)
    return _S


def embed(texts):
    return init()["embedder"].encode(list(texts))


# ════════════════════════════════════════════════════════════════════════════
# 查詢處理（3.3.10、3.4.3）
# ════════════════════════════════════════════════════════════════════════════
def is_english(text):
    alpha = [c for c in text if c.isalpha()]
    if not alpha:
        return False
    return sum(1 for c in alpha if ord(c) < 128) / len(alpha) > C.EN_RATIO


def english_keywords(question):
    """中文問題 → 不超過六個英文醫學關鍵詞（固定用 QUERY_MODEL，溫度 0）。"""
    import ollama
    prompt = (f"Extract only the medical English keywords (max {C.MAX_EN_KEYWORDS} words, "
              f"no sentence, no prefix) for this query: {question} /no_think")
    msgs = [{"role": "user", "content": prompt}]
    opts = {"temperature": 0, "seed": C.SEED}
    try:
        r = ollama.chat(model=C.QUERY_MODEL, messages=msgs, options=opts, think=False)
    except TypeError:                         # 舊版 ollama 套件沒有 think 參數
        r = ollama.chat(model=C.QUERY_MODEL, messages=msgs, options=opts)
    txt = r["message"]["content"] or ""
    txt = re.sub(r"(?s)<think>.*?</think>", " ", txt)
    txt = txt.replace('"', " ").replace("'", " ")
    txt = re.sub(r"(?i)(here are|the english keywords|keywords?|translation|sure|certainly|below|:|\n|-|,)", " ", txt)
    words = re.findall(r"[A-Za-z][A-Za-z0-9]*", txt)
    return " ".join(words[:C.MAX_EN_KEYWORDS])


# ════════════════════════════════════════════════════════════════════════════
# 混合式檢索（3.3.9、3.4.4）
# ════════════════════════════════════════════════════════════════════════════
_reranker = None

def retrieve(query, top_k=C.TOP_K, n_candidates=C.N_CANDIDATES):
    """
    回傳 dict：evidence（前 top_k 片段，含編號與中繼資料）、log（各方法候選與融合名次）、seconds。
    七份排名進入 RRF：原始、正向、反向三組查詢各有向量與英文關鍵字檢索，另加原始問題的中文關鍵字檢索。
    """
    S = init()
    t0 = time.perf_counter()
    en = "" if is_english(query) else english_keywords(query)
    queries = {
        "original": query,
        "positive": f"{query} {C.POS_TERMS}",
        "negative": f"{query} {C.NEG_TERMS}",
    }
    vecs = embed(list(queries.values()))
    lists = {}
    for (name, q), v in zip(queries.items(), vecs):
        dense = S["col"].query(query_embeddings=[np.asarray(v).tolist()], n_results=n_candidates)
        lists[f"dense_{name}"] = dense["ids"][0]
        # 關鍵字檢索分兩份：中文斷詞結果對中文在地資料、英文詞（問題中的英文藥名＋英文關鍵詞）對英文資料。
        # 兩者合成一份查詢時，長的中文敘述會蓋過藥名，所以分開排名後再一起進入 RRF。
        toks = tokenize(q)
        zh = [t for t in toks if not t.isascii()]
        en_toks = [t for t in toks + tokenize(en) if t.isascii() and not t.isdigit()]   # 純數字（劑量、檢驗值）不拿來比對
        # 中文關鍵字只用原始問題檢索一次：正向／反向附加詞對應的是英文仿單章節，
        # 三組查詢的中文部分幾乎相同，重複投票會讓無關的中文長文片段擠進前幾名（預試發現）。
        if name == "original":
            lists[f"bm25zh_{name}"] = [S["ids"][i] for i in S["bm25"].top(zh, n_candidates)]
        lists[f"bm25en_{name}"] = [S["ids"][i] for i in S["bm25"].top(en_toks, n_candidates)]
    fused = rrf(list(lists.values()))
    cand = [i for i, _ in fused[:max(top_k, n_candidates)]]
    got = S["col"].get(ids=cand, include=["documents", "metadatas"])
    by_id = {i: (d, m) for i, d, m in zip(got["ids"], got["documents"], got["metadatas"])}
    cand = [i for i in cand if i in by_id]

    reranked = False
    if C.USE_RERANKER:                             # 不在論文設計內，僅供消融比較
        global _reranker
        try:
            if _reranker is None:
                from sentence_transformers import CrossEncoder
                _reranker = CrossEncoder(C.RERANK_MODEL, max_length=512)
            sc = _reranker.predict([(query, by_id[i][0]) for i in cand])
            cand = [cand[j] for j in sorted(range(len(cand)), key=lambda j: -float(sc[j]))]
            reranked = True
        except Exception as e:
            print(f"⚠ 重排序不可用，維持 RRF 排名：{e}")

    final = cand[:top_k]
    evidence = []
    for n, did in enumerate(final, 1):
        doc, meta = by_id[did]
        evidence.append({"n": n, "id": did, "source": meta.get("source", ""),
                         "name": meta.get("drug_name", ""), "text": doc})
    seconds = time.perf_counter() - t0
    return {
        "query": query, "evidence": evidence, "seconds": round(seconds, 3),
        "log": {"english_keywords": en, "queries": queries, "candidates": lists,
                "fused": [[i, round(s, 6)] for i, s in fused[:n_candidates]],
                "final_ids": final, "reranked": reranked,
                "params": {"n_candidates": n_candidates, "top_k": top_k, "rrf_k": C.RRF_K}},
    }


def source_list(evidence):
    """同一來源名稱只列一次（3.4.4）。"""
    seen, out = set(), []
    for e in evidence:
        if e["source"] not in seen:
            seen.add(e["source"]); out.append(e["source"])
    return out


# ════════════════════════════════════════════════════════════════════════════
# 案例與提示詞（3.4.2、3.4.5、3.4.7、3.5.5）
# ════════════════════════════════════════════════════════════════════════════
CASE_FIELDS = [("age_sex", "年齡與性別"), ("diagnoses", "主要診斷與共病"),
               ("medications", "目前用藥"), ("labs", "相關檢驗數值"),
               ("allergies", "過敏史"), ("question", "用藥問題")]

def case_text(case):
    """結構化案例 → 固定格式的案例文字；也接受自由文字（展示介面用）。"""
    if isinstance(case, str):
        return f"用藥問題：{case}"
    return "\n".join(f"{label}：{case.get(key) or '未提供'}" for key, label in CASE_FIELDS)


def case_query(case):
    """檢索用的查詢文字：用藥問題 + 診斷 + 目前用藥。"""
    if isinstance(case, str):
        return case
    return "；".join(str(case[k]) for k in ("question", "diagnoses", "medications") if case.get(k))


PROMPT_ROLE = ("你是協助醫院藥師整理資料的助理。請依下列案例資料"
               "{with_evidence}，撰寫一份 SOAP 格式的藥事諮詢文件草稿，供藥師複核。")

PROMPT_FORMAT = """【輸出格式】
請依序輸出下列四段，段落標題固定，不得增減：
S（主觀資料）：整理案例中的主訴與用藥問題。
O（客觀資料）：整理診斷、目前用藥與檢驗數值。
A（評估）：說明適應症、劑量適切性、禁忌、交互作用與特殊族群考量。
P（計畫）：提出用藥建議、監測項目與後續追蹤。
全文以繁體中文撰寫，藥品名稱保留英文學名，總長度不超過 {limit} 字。"""

PROMPT_RULES_RAG = """【限制規則】
1. 只能依據案例資料與上列檢索證據作答。
2. A、P 兩段的每項敘述後，以 [編號] 標示所依據的證據；沒有對應證據的敘述不得標示編號，並註明為「一般藥學知識」。
3. 證據不足以回答時，寫明「現有資料不足以判斷」並說明缺少何種資訊，不得自行補寫。
4. S、O 兩段只能使用案例提供的資料，不得新增案例未提供的病人資訊。
5. 不得提供沒有依據的劑量數值。
6. 文件最後以「引用來源：」列出所引用證據的編號與來源名稱。"""

PROMPT_RULES_NORAG = """【限制規則】
1. 只能依據案例資料作答。
2. 資訊不足以回答時，寫明「現有資料不足以判斷」並說明缺少何種資訊，不得自行補寫。
3. S、O 兩段只能使用案例提供的資料，不得新增案例未提供的病人資訊。
4. 不得提供沒有依據的劑量數值。"""


def build_prompt(case, evidence=None):
    """五個部分依固定順序組成；無 RAG 路徑省略第 (3) 部分，其餘相同。"""
    rag = bool(evidence)
    parts = [PROMPT_ROLE.format(with_evidence="與檢索證據" if rag else ""),
             "【案例資料】\n" + case_text(case)]
    if rag:
        ev = "\n\n".join(f"[{e['n']}]（來源：{e['source']}｜名稱：{e['name']}）\n{e['text']}" for e in evidence)
        parts.append("【檢索證據】\n" + ev)
    parts.append(PROMPT_FORMAT.format(limit=C.WORD_LIMIT))
    parts.append(PROMPT_RULES_RAG if rag else PROMPT_RULES_NORAG)
    return "\n\n".join(parts)


# ════════════════════════════════════════════════════════════════════════════
# 生成與效能量測（3.4.6、3.6.8）
# ════════════════════════════════════════════════════════════════════════════
def _get(obj, key, default=None):
    try:
        v = obj[key]
    except Exception:
        v = getattr(obj, key, default)
    return default if v is None else v


def ollama_options():
    return {"temperature": C.TEMPERATURE, "seed": C.SEED,
            "num_predict": C.MAX_TOKENS, "num_ctx": C.NUM_CTX}


def ollama_memory_gb(model):
    """Ollama 回報的該模型載入後占用記憶體（GB）。"""
    import ollama
    try:
        for m in _get(ollama.ps(), "models", []):
            name = _get(m, "model", "") or _get(m, "name", "")
            if name.split(":")[0] == model.split(":")[0]:
                return round(_get(m, "size", 0) / 1e9, 2)
    except Exception:
        pass
    return None


def ollama_unload(model):
    import ollama
    try:
        ollama.generate(model=model, prompt="", keep_alive=0)
    except Exception:
        pass


def generate_ollama(model, prompt):
    """串流生成；回傳輸出文字與效能紀錄。"""
    import ollama
    kwargs = dict(model=model, messages=[{"role": "user", "content": prompt}],
                  options=ollama_options(), stream=True)
    if C.THINK is not None:
        kwargs["think"] = C.THINK
    t0 = time.perf_counter()
    ttft, parts, last = None, [], None
    for ch in ollama.chat(**kwargs):
        msg = _get(ch, "message", {})
        piece = _get(msg, "content", "") or ""
        if ttft is None and (piece or _get(msg, "thinking", "")):
            ttft = time.perf_counter() - t0
        parts.append(piece)
        last = ch
    total = time.perf_counter() - t0
    raw = "".join(parts)
    out_tok = _get(last, "eval_count", 0)
    eval_ns = _get(last, "eval_duration", 0)
    return {
        "raw": raw,
        "output": re.sub(r"(?s)<think>.*?</think>", "", raw).strip(),
        "ttft_s": round(ttft, 3) if ttft is not None else None,
        "total_s": round(total, 3),
        "output_tokens": out_tok,
        "prompt_tokens": _get(last, "prompt_eval_count", None),
        "tokens_per_s": round(out_tok / (eval_ns / 1e9), 2) if eval_ns else None,   # 式 (3-11)
        "memory_gb": ollama_memory_gb(model),
    }


_HF = {}

def hf_load(model_id):
    if model_id in _HF:
        return _HF[model_id]
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    dev = os.getenv("MEDGEMMA_DEVICE", "mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).to(dev)
    mdl.eval()
    _HF[model_id] = (tok, mdl, dev)
    return _HF[model_id]


def hf_unload(model_id):
    if model_id in _HF:
        import torch, gc
        del _HF[model_id]
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


def generate_transformers(model_id, prompt):
    import torch
    from transformers import TextIteratorStreamer
    tok, mdl, dev = hf_load(model_id)
    torch.manual_seed(C.SEED)
    inputs = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                     return_tensors="pt", return_dict=True).to(mdl.device)
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    t0 = time.perf_counter()
    th = threading.Thread(target=lambda: mdl.generate(**inputs, max_new_tokens=C.MAX_TOKENS,
                                                      do_sample=False, streamer=streamer))
    th.start()
    ttft, parts = None, []
    for piece in streamer:
        if ttft is None and piece:
            ttft = time.perf_counter() - t0
        parts.append(piece)
    th.join()
    total = time.perf_counter() - t0
    out = "".join(parts).strip()
    n_out = len(tok(out, add_special_tokens=False)["input_ids"])
    mem = None
    try:
        if dev == "mps":
            mem = round(torch.mps.driver_allocated_memory() / 1e9, 2)
    except Exception:
        pass
    gen_s = total - (ttft or 0)
    return {"raw": out, "output": out, "ttft_s": round(ttft, 3) if ttft is not None else None,
            "total_s": round(total, 3), "output_tokens": n_out,
            "prompt_tokens": int(inputs["input_ids"].shape[-1]),
            "tokens_per_s": round(n_out / gen_s, 2) if gen_s > 0 else None, "memory_gb": mem}


def generate(model_cfg, prompt):
    if model_cfg["backend"] == "transformers":
        return generate_transformers(model_cfg["model"], prompt)
    return generate_ollama(model_cfg["model"], prompt)


# ════════════════════════════════════════════════════════════════════════════
# 輸出檢查（3.4.8 引用錯誤、3.5.2 失敗輸出）與盲測版本（3.6.1）
# ════════════════════════════════════════════════════════════════════════════
_RE_CITE = re.compile(r"[\[【［]\s*(\d{1,2}(?:\s*[,、，\-–]\s*\d{1,2})*)\s*[\]】］]")
_RE_SRC_TAIL = re.compile(r"(?s)\n[ \t#*]*(?:引用來源|參考來源|資料來源|參考資料|來源)[ \t*]*[:：].*$")

def cited_numbers(text):
    nums = []
    for grp in _RE_CITE.findall(text or ""):
        nums.extend(int(x) for x in re.findall(r"\d+", grp))
    return nums


def check_output(text, n_evidence):
    """自動檢查：SOAP 四段是否齊全、中文比例、引用編號是否存在。僅供分類參考，不取代人工判讀。"""
    t = text or ""
    has = {k: bool(re.search(rf"(?m)^[ \t#*]*{k}\s*[（(:：]", t)) for k in "SOAP"}
    cjk = len("".join(_RE_CJK.findall(t)))
    letters = sum(1 for c in t if c.isalpha())
    cites = cited_numbers(t)
    return {"empty": not t.strip(), "soap_complete": all(has.values()), "soap_sections": has,
            "cjk_ratio": round(cjk / letters, 3) if letters else 0.0, "chars": len(t),
            "citations": len(cites),
            "invalid_citations": sum(1 for n in cites if n < 1 or n > n_evidence)}


def blind_version(text):
    """送評版本：移除證據編號與文末來源清單，只留 SOAP 本文（3.6.1）。"""
    t = _RE_SRC_TAIL.sub("", text or "")
    t = re.sub(r"(?m)^[ \t]*[\[【［]\s*\d{1,2}\s*[\]】］][ \t]*[（(]來源[:：][^\n]*\n(?:Drug: [^\n]*\n)?", "", t)   # 模型照抄的證據標頭
    t = re.sub(r"[（(]來源[:：][^）)\n]*[）)]", "", t)
    t = _RE_CITE.sub("", t)
    t = re.sub(r"[（(\[【［]\s*一般藥學知識\s*[）)\]】］]", "", t)
    t = re.sub(r"[ \t]+([，。；、])", r"\1", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()

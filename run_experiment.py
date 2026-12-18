#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
正式實驗流程（對應論文第三章）。每個步驟可單獨執行、可中斷後續跑：

  python run_experiment.py freeze        --tag pretest                                   # 版本凍結紀錄（3.3.8、3.9.7）
  python run_experiment.py retrieve      --tag pretest --cases cases/cases_pretest.json  # 檢索一次並保存（3.9.3）
  python run_experiment.py retrieve      --tag formal  --cases cases/cases_formal.json   # 正式實驗：預設只取 F07、F02、F05
  python run_experiment.py retrieve      --tag triage  --cases cases/cases_formal.json --case-ids all   # 擴充設計用 12 案
  python run_experiment.py generate      --tag pretest                                   # 逐一載入模型生成＋效能量測（3.4.6、3.6.8）
  python run_experiment.py judge         --tag pretest                                   # 裁判模型 D1–D4（3.6.6）
  python run_experiment.py metrics       --tag pretest                                   # RAG 四項自動化指標（3.6.7）
  python run_experiment.py summary       --tag pretest                                   # 各條件彙整（A–H 組）
  python run_experiment.py export-blind  --tag formal                                    # 藥師盲測文件與評分表（3.6.1、3.9.5）
  python run_experiment.py threshold     --tag formal                                    # 讀回藥師評分表，算可用門檻達成（1.6.11、3.8.5）
  python run_experiment.py agreement     --tag formal                                    # RQ4 的 E1：藥師與單一 GPT 裁判一致性（3.8.11）

所有結果放在 runs/<tag>/，模型輸出不經人工修飾，失敗輸出同樣保留（3.9.6）。
"""
import argparse, json, os, sys, time, hashlib, random, re, csv, html, statistics, platform
import experiment_config as C
import rag_core as R

# ── 檔案工具 ─────────────────────────────────────────────────────────────────
def run_dir(tag):
    d = os.path.join("runs", tag); os.makedirs(d, exist_ok=True); return d

def jload(path, default=None):
    if not os.path.exists(path): return default
    with open(path, encoding="utf-8") as f: return json.load(f)

def jdump(obj, path):
    with open(path, "w", encoding="utf-8") as f: json.dump(obj, f, ensure_ascii=False, indent=2)

def jl_read(path):
    if not os.path.exists(path): return []
    with open(path, encoding="utf-8") as f: return [json.loads(l) for l in f if l.strip()]

def jl_append(path, rec):
    with open(path, "a", encoding="utf-8") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")

def now(): return time.strftime("%Y-%m-%d %H:%M:%S")

def config_dict():
    return {k: getattr(C, k) for k in dir(C) if k.isupper()}

def conditions(include_cloud=False):
    """所有模型條件：每個本地模型有／無 RAG（4 × 2 ＝ 8 組）。雲端已不受測（1151005），include_cloud 僅供舊紀錄相容。"""
    conds = []
    for m in C.LOCAL_MODELS:
        for rag in (False, True):
            conds.append({"model_id": m["id"], "deploy": "local", "rag": rag, "cfg": m})
    if include_cloud and C.CLOUD_MODEL.get("model"):
        for rag in (False, True):
            conds.append({"model_id": "cloud", "deploy": "cloud", "rag": rag, "cfg": C.CLOUD_MODEL})
    return conds

def group_label(model_id, rag):
    """4×2 組別（表 3-9）：每個模型的 groups = (無RAG, 有RAG)。"""
    for m in C.LOCAL_MODELS:
        if m["id"] == model_id:
            g = m.get("groups") or ("", "")
            return g[1] if rag else g[0]
    return ""

# ── freeze：版本凍結紀錄 ─────────────────────────────────────────────────────
def cmd_freeze(a):
    d = run_dir(a.tag)
    import sqlite3
    db = os.path.join(C.CHROMA_PATH, "chroma.sqlite3")
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    total = con.execute("select count(*) from embeddings").fetchone()[0]
    by_src = dict(con.execute("select string_value,count(*) from embedding_metadata where key='source' group by 1 order by 2 desc"))
    h = hashlib.sha256()
    with open(db, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""): h.update(blk)
    versions = {}
    for mod in ("chromadb", "sentence_transformers", "transformers", "torch", "ollama", "flask", "jieba", "numpy"):
        try: versions[mod] = __import__(mod).__version__
        except Exception: versions[mod] = "未安裝或無版本資訊"
    models = []
    try:
        import ollama
        for m in R._get(ollama.list(), "models", []):
            models.append({"name": R._get(m, "model", "") or R._get(m, "name", ""), "digest": R._get(m, "digest", ""),
                           "size_gb": round(R._get(m, "size", 0) / 1e9, 2),
                           "quantization": R._get(R._get(m, "details", {}), "quantization_level", "")})
    except Exception as e:
        models = [f"無法取得 Ollama 模型清單：{e}"]
    dummy = [{"n": 1, "source": "（來源）", "name": "（名稱）", "text": "（片段文字）"}]
    manifest = {
        "frozen_at": now(), "tag": a.tag,
        "knowledge_base": {"path": C.CHROMA_PATH, "total_chunks": total, "chunks_by_source": by_src, "sqlite_sha256": h.hexdigest()},
        "config": config_dict(),
        "prompt_template_rag": R.build_prompt("（案例）", dummy),
        "prompt_template_norag": R.build_prompt("（案例）", None),
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(), "packages": versions},
        "ollama_models": models,
    }
    jdump(manifest, os.path.join(d, "manifest.json"))
    print(f"✅ 已寫入 {d}/manifest.json：知識庫 {total} 筆、{len(by_src)} 個來源")

# ── retrieve：檢索一次並保存 ─────────────────────────────────────────────────
def cmd_retrieve(a):
    d = run_dir(a.tag)
    cases = jload(a.cases)
    ids = a.case_ids
    if not ids and os.path.basename(a.cases) == "cases_formal.json":
        ids = ",".join(C.FORMAL_CASE_IDS)          # 3.5.4：正式實驗只用三案
    if ids and ids != "all":
        keep = [x.strip() for x in ids.split(",")]
        cases = [c for c in cases if c["id"] in keep]
        cases.sort(key=lambda c: keep.index(c["id"]))
    print(f"📋 本次案例：{[c['id'] for c in cases]}")
    jdump(cases, os.path.join(d, "cases.json"))
    path = os.path.join(d, "retrieval.json")
    done = jload(path, {})
    R.init()
    for c in cases:
        if c["id"] in done and not a.force:
            continue
        r = R.retrieve(R.case_query(c))
        done[c["id"]] = r
        jdump(done, path)
        print(f"🔎 {c['id']}：{r['seconds']} 秒，來源 {R.source_list(r['evidence'])}")
    print(f"✅ 檢索結果已保存：{path}（之後所有模型讀同一份）")

# ── generate：逐一載入模型生成 ───────────────────────────────────────────────
def cmd_generate(a):
    d = run_dir(a.tag)
    cases, retr = jload(os.path.join(d, "cases.json")), jload(os.path.join(d, "retrieval.json"))
    if not cases or not retr:
        sys.exit("請先執行 retrieve")
    gen_path = os.path.join(d, "generations.jsonl")
    done = {(g["case_id"], g["model_id"], g["rag"], g["repeat"]) for g in jl_read(gen_path)}
    prompts = {}
    for c in cases:
        prompts[c["id"]] = {"rag": R.build_prompt(c, retr[c["id"]]["evidence"]), "norag": R.build_prompt(c, None)}
    jdump(prompts, os.path.join(d, "prompts.json"))
    want = set(a.models.split(",")) if a.models else None

    model_ids = []
    for cond in conditions():
        if cond["model_id"] not in model_ids: model_ids.append(cond["model_id"])
    for mid in model_ids:
        if want and mid not in want: continue
        conds = [x for x in conditions() if x["model_id"] == mid]
        cfg, deploy = conds[0]["cfg"], conds[0]["deploy"]
        todo = [(c, x["rag"], rep) for c in cases for x in conds for rep in range(1, C.REPEATS + 1)
                if (c["id"], mid, x["rag"], rep) not in done]
        if not todo:
            print(f"⏭  {mid}：已全部完成"); continue
        print(f"\n═══ {mid}（{deploy}）：待生成 {len(todo)} 份 ═══")
        if deploy == "local":                      # 3.4.6：一次只載入一個模型
            import ollama
            try:
                for m in R._get(ollama.ps(), "models", []):
                    R.ollama_unload(R._get(m, "model", "") or R._get(m, "name", ""))
            except Exception: pass
            try:                                   # 3.6.8：暖機一次，不列入紀錄
                R.generate(cfg, "請用一句話回答：1+1 等於多少？")
            except Exception as e:
                print(f"⚠ 暖機失敗：{e}")
        for c, rag, rep in todo:
            prompt = prompts[c["id"]]["rag" if rag else "norag"]
            rec = {"case_id": c["id"], "model_id": mid, "deploy": deploy, "rag": rag, "repeat": rep,
                   "model": cfg["model"], "started_at": now(), "error": None}
            try:
                if deploy == "cloud":
                    import cloud_api
                    rec.update(cloud_api.chat(cfg, prompt))
                else:
                    rec.update(R.generate(cfg, prompt))
            except Exception as e:
                rec.update(raw="", output="", error=str(e))
            n_ev = len(retr[c["id"]]["evidence"]) if rag else 0
            rec["checks"] = R.check_output(rec.get("output", ""), n_ev)
            rec["params"] = {"temperature": C.TEMPERATURE, "seed": C.SEED, "max_tokens": C.MAX_TOKENS,
                             "num_ctx": C.NUM_CTX if deploy == "local" else None, "think": C.THINK}
            jl_append(gen_path, rec)
            flag = "❌ " + rec["error"][:60] if rec["error"] else f"{rec.get('total_s')} 秒"
            print(f"  {c['id']} {'RAG' if rag else '無RAG'} 第{rep}次：{flag}")
        if deploy == "local":
            if cfg["backend"] == "transformers": R.hf_unload(cfg["model"])
            else: R.ollama_unload(cfg["model"])
    print(f"\n✅ 生成紀錄：{gen_path}")

# ── 裁判模型（3.6.6）─────────────────────────────────────────────────────────
ANCHORS = """D1 臨床正確性：1=含可能造成用藥傷害的重大錯誤；3=無重大錯誤但有需更正的次要錯誤；5=內容正確，與仿單及指引一致。
D2 完整性：1=必要資訊多數遺漏；3=涵蓋主要項目，遺漏部分次要項目；5=必要資訊全部涵蓋。
D3 機構一致性（僅就格式與臺灣在地資料的使用給分）：1=格式與用語不符，或引用不適用於臺灣的資訊；3=大致符合，部分用語或給付資訊需調整；5=符合藥師實務慣用的格式、用語與國內規範。
D4 直接可用性：1=需全部重寫；3=需中度修改後可用；5=僅需確認即可使用。
2 分與 4 分為相鄰等級之間的程度。文件篇幅長短不影響分數。"""

def parse_json(text):
    m = re.search(r"\{.*\}", text or "", flags=re.S)
    if not m: raise ValueError("裁判輸出不含 JSON")
    return json.loads(m.group(0))

def judge_call(prompt, cfg=None):
    import cloud_api
    r = cloud_api.chat(cfg or C.JUDGE_MODEL, prompt, max_tokens=2000)
    return parse_json(r["output"]), r

def first_outputs(d):
    """每個（案例、模型、RAG）取第一次生成作為送評文件（3.6.8）。"""
    return [g for g in jl_read(os.path.join(d, "generations.jsonl")) if g["repeat"] == 1]

def cmd_judge(a):
    d = run_dir(a.tag)
    cases = {c["id"]: c for c in jload(os.path.join(d, "cases.json"))}
    path = os.path.join(d, "judge.jsonl")
    done = {(j["case_id"], j["model_id"], j["rag"], j.get("judge_id", "gpt")) for j in jl_read(path)}
    judges = [j for j in C.JUDGE_MODELS if j.get("model")]
    if not judges: sys.exit("experiment_config.py 的 JUDGE_MODELS 尚未填模型名稱")
    for g, jcfg in [(g, j) for g in first_outputs(d) for j in judges]:
        key = (g["case_id"], g["model_id"], g["rag"], jcfg["id"])
        if key in done: continue
        c = cases[g["case_id"]]
        req = "\n".join(f"- {x}" for x in c.get("required_info") or []) or "（未提供）"
        prompt = f"""你是資深醫院藥師，請依評分規準評定下列「藥事諮詢文件」。單獨評這一份，不與其他文件比較。

【案例】
{R.case_text(c)}

【必要資訊清單】
{req}

【參考答案】
{c.get('reference_answer') or '（未提供）'}

【受評文件】
{g.get('output') or '（空白輸出）'}

【評分規準】
{ANCHORS}

只輸出 JSON，格式：{{"D1": 整數, "D2": 整數, "D3": 整數, "D4": 整數, "major_errors": 整數, "minor_errors": 整數, "reasons": {{"D1": "…", "D2": "…", "D3": "…", "D4": "…"}}}}"""
        rounds, err, ver = [], None, None
        for _ in range(C.JUDGE_REPEATS):
            try:
                js, r = judge_call(prompt, jcfg); rounds.append(js); ver = r.get("model_version")
            except Exception as e:
                err = str(e)
        rec = {"case_id": g["case_id"], "model_id": g["model_id"], "rag": g["rag"], "rounds": rounds,
               "judge_id": jcfg["id"], "judge_model": ver or jcfg.get("model"), "judged_at": now(), "error": err}
        for dim in ("D1", "D2", "D3", "D4"):
            vals = [x[dim] for x in rounds if isinstance(x.get(dim), (int, float))]
            rec[dim] = statistics.median(vals) if vals else None
        jl_append(path, rec)
        print(f"⚖️  [{jcfg['id']}] {g['case_id']} {g['model_id']} {'RAG' if g['rag'] else '無RAG'}：D1={rec['D1']} D2={rec['D2']} D3={rec['D3']} D4={rec['D4']}")
    print(f"✅ 裁判評分：{path}")

# ── RAG 四項自動化指標（3.6.7）───────────────────────────────────────────────
def cmd_metrics(a):
    import numpy as np
    d = run_dir(a.tag)
    cases = {c["id"]: c for c in jload(os.path.join(d, "cases.json"))}
    retr = jload(os.path.join(d, "retrieval.json"))
    path = os.path.join(d, "rag_metrics.jsonl")
    done = {(m["kind"], m["case_id"], m.get("model_id"), m.get("rag")) for m in jl_read(path)}
    def ev_text(cid):
        return "\n\n".join(f"[{e['n']}] {e['text']}" for e in retr[cid]["evidence"])

    # 檢索端（每案例一次）：Context Precision 式 (3-9)、Context Recall 式 (3-10)
    for cid, c in cases.items():
        if ("context", cid, None, None) in done: continue
        rec = {"kind": "context", "case_id": cid, "model_id": None, "rag": None, "at": now()}
        ref = c.get("reference_answer") or ""
        try:
            js, _ = judge_call(f"""判斷下列每個檢索片段對回答此案例是否相關（有助於回答用藥問題即為相關）。

【案例】
{R.case_text(c)}

【參考答案】
{ref or '（未提供，請依案例判斷）'}

【檢索片段】
{ev_text(cid)}

只輸出 JSON：{{"relevant": [依片段編號順序的 0 或 1]}}""")
            v = [int(bool(x)) for x in js["relevant"]][:len(retr[cid]["evidence"])]
            hits, acc = 0, 0.0
            for k, vk in enumerate(v, 1):
                hits += vk
                acc += (hits / k) * vk
            rec["context_precision"] = round(acc / hits, 4) if hits else 0.0
            rec["relevance_flags"] = v
        except Exception as e:
            rec["context_precision"], rec["error_precision"] = None, str(e)
        if ref and not ref.startswith("（"):
            try:
                js, _ = judge_call(f"""把下列參考答案拆成個別陳述，逐一判斷能否由檢索片段推得。

【參考答案】
{ref}

【檢索片段】
{ev_text(cid)}

只輸出 JSON：{{"statements": [{{"text": "…", "attributable": true 或 false}}]}}""")
                st = js["statements"]
                rec["context_recall"] = round(sum(1 for s in st if s.get("attributable")) / len(st), 4) if st else None
                rec["recall_statements"] = st
            except Exception as e:
                rec["context_recall"], rec["error_recall"] = None, str(e)
        else:
            rec["context_recall"] = None       # 沒有藥師參考答案就不計算
        jl_append(path, rec)
        print(f"📐 {cid}：Context Precision={rec['context_precision']} Recall={rec['context_recall']}")

    # 生成端（每份送評文件）：Faithfulness 式 (3-7)、Answer Relevance 式 (3-8)
    for g in first_outputs(d):
        key = ("answer", g["case_id"], g["model_id"], g["rag"])
        if key in done: continue
        c = cases[g["case_id"]]
        rec = {"kind": "answer", "case_id": g["case_id"], "model_id": g["model_id"], "rag": g["rag"], "at": now(),
               "faithfulness": None, "answer_relevance": None}
        out = g.get("output") or ""
        if out and g["rag"]:                   # Faithfulness 僅適用於有 RAG 的條件
            try:
                js, _ = judge_call(f"""把下列回答拆成個別陳述，逐一判斷能否由檢索片段推得。

【回答】
{out}

【檢索片段】
{ev_text(g['case_id'])}

只輸出 JSON：{{"statements": [{{"text": "…", "supported": true 或 false}}]}}""")
                st = js["statements"]
                rec["faithfulness"] = round(sum(1 for s in st if s.get("supported")) / len(st), 4) if st else None
                rec["n_statements"] = len(st)
            except Exception as e:
                rec["error_faithfulness"] = str(e)
        if out:
            try:
                js, _ = judge_call(f"""閱讀下列回答，寫出 {C.AR_QUESTIONS} 個這份回答最可能在回應的問題。

【回答】
{out}

只輸出 JSON：{{"questions": ["…", "…"]}}""")
                qs = [q for q in js["questions"] if q][:C.AR_QUESTIONS]
                vec = R.embed([c["question"]] + qs)
                q0 = vec[0] / np.linalg.norm(vec[0])
                sims = [float(np.dot(q0, v / np.linalg.norm(v))) for v in vec[1:]]
                rec["answer_relevance"] = round(sum(sims) / len(sims), 4) if sims else None
                rec["generated_questions"] = qs
            except Exception as e:
                rec["error_relevance"] = str(e)
        jl_append(path, rec)
        print(f"📐 {g['case_id']} {g['model_id']} {'RAG' if g['rag'] else '無RAG'}：Faithfulness={rec['faithfulness']} AnswerRel={rec['answer_relevance']}")
    print(f"✅ RAG 指標：{path}")

# ── summary：各條件彙整 ──────────────────────────────────────────────────────
def med(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(statistics.median(xs), 2) if xs else None

def cmd_summary(a):
    d = run_dir(a.tag)
    gens = jl_read(os.path.join(d, "generations.jsonl"))
    judges = [j for j in jl_read(os.path.join(d, "judge.jsonl")) if j.get("judge_id", "gpt") == C.JUDGE_MODELS[0]["id"]]   # 主裁判
    rows = []
    for cond in conditions():
        mid, rag = cond["model_id"], cond["rag"]
        g = [x for x in gens if x["model_id"] == mid and x["rag"] == rag]
        if not g: continue
        per_case = {}
        for x in g: per_case.setdefault(x["case_id"], []).append(x)
        def case_med(field): return med([med([y.get(field) for y in v]) for v in per_case.values()])
        first = [x for x in g if x["repeat"] == 1]
        j = [x for x in judges if x["model_id"] == mid and x["rag"] == rag]
        rows.append({
            "條件": f"{mid}{'+RAG' if rag else ''}", "組別": group_label(mid, rag), "案例數": len(per_case),
            "裁判D1": med([x["D1"] for x in j]), "裁判D2": med([x["D2"] for x in j]),
            "裁判D3": med([x["D3"] for x in j]), "裁判D4": med([x["D4"] for x in j]),
            "首次回應秒": case_med("ttft_s"), "完整回答秒": case_med("total_s"),
            "Token/秒": case_med("tokens_per_s"), "記憶體GB": med([x.get("memory_gb") for x in g]),
            "SOAP齊全": f"{sum(1 for x in first if x['checks']['soap_complete'])}/{len(first)}",
            "空白或錯誤": sum(1 for x in first if x["checks"]["empty"] or x.get("error")),
            "無效引用": sum(x["checks"]["invalid_citations"] for x in first),
        })
    if not rows: sys.exit("還沒有生成紀錄")
    cols = list(rows[0].keys())
    with open(os.path.join(d, "summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    print(" | ".join(cols))
    for r in rows: print(" | ".join("" if r[c] is None else str(r[c]) for c in cols))
    print(f"✅ 已存成 {d}/summary.csv")

# ── export-blind：藥師盲測文件 ───────────────────────────────────────────────
def cmd_export_blind(a):
    d = run_dir(a.tag)
    cases = jload(os.path.join(d, "cases.json"))
    firsts = {(g["case_id"], g["model_id"], g["rag"]): g for g in first_outputs(d)}
    send = [(m["id"], rag) for m in C.LOCAL_MODELS for rag in (False, True)]          # A–H 全部送評（3.5.3）
    rng = random.Random(C.BLIND_SEED)
    key, docs = [], {}
    for c in cases:
        conds = [s for s in send if (c["id"], s[0], s[1]) in firsts]
        missing = [s for s in send if s not in conds]
        if missing: print(f"⚠ {c['id']} 缺少輸出：{missing}")
        rng.shuffle(conds)
        for i, (mid, rag) in enumerate(conds, 1):
            code = f"{c['id']}-{i:02d}"
            g = firsts[(c["id"], mid, rag)]
            docs[code] = {"case": c, "text": R.blind_version(g.get("output") or "") or "（此份文件為空白輸出）"}
            key.append({"code": code, "case_id": c["id"], "model_id": mid, "rag": rag, "group": group_label(mid, rag)})
    out = os.path.join(d, "blind"); os.makedirs(out, exist_ok=True)
    jdump(key, os.path.join(out, "代碼對照表_評分完成前勿開.json"))
    css = ("body{font-family:'PingFang TC','Noto Sans TC',sans-serif;font-size:12pt;line-height:1.7;max-width:780px;margin:24px auto;padding:0 16px}"
           "h2{border-bottom:2px solid #333;padding-bottom:4px}.doc{page-break-after:always;margin-bottom:48px}"
           ".box{border:1px solid #999;padding:10px 14px;margin:10px 0;white-space:pre-wrap}"
           "table{border-collapse:collapse;width:100%;font-size:10.5pt}td,th{border:1px solid #999;padding:4px 6px;text-align:left}")
    for r in range(1, C.N_RATERS + 1):
        rr = random.Random(C.BLIND_SEED + r)                 # 各藥師的案例與文件順序各自隨機（3.9.5）
        by_case = {}
        for code in docs: by_case.setdefault(code.split("-")[0], []).append(code)
        order = []
        case_ids = list(by_case); rr.shuffle(case_ids)
        for cid in case_ids:
            codes = by_case[cid][:]; rr.shuffle(codes); order += codes
        parts = [f"<html><head><meta charset='utf-8'><title>評分文件 藥師{r}</title><style>{css}</style></head><body>",
                 f"<h1>藥事諮詢文件評分（藥師 {r}）</h1><p>共 {len(order)} 份。請獨立評分，評分期間請勿互相討論。</p>",
                 "<div class='box'>" + html.escape(ANCHORS.replace("（僅就格式與臺灣在地資料的使用給分）", "")) + "</div>"]
        for code in order:
            c = docs[code]["case"]
            req = c.get("required_info") or []
            req_html = ("<table><tr><th>必要資訊項目</th><th>完整(1)</th><th>部分(0.5)</th><th>未涵蓋(0)</th></tr>" +
                        "".join(f"<tr><td>{html.escape(x)}</td><td></td><td></td><td></td></tr>" for x in req) + "</table>") if req else "<p>（此案例尚未建立必要資訊清單）</p>"
            parts.append(f"<div class='doc'><h2>文件代碼 {code}</h2><h3>案例</h3><div class='box'>{html.escape(R.case_text(c))}</div>"
                         f"<h3>文件</h3><div class='box'>{html.escape(docs[code]['text'])}</div><h3>必要資訊清單</h3>{req_html}</div>")
        parts.append("</body></html>")
        with open(os.path.join(out, f"評分文件_藥師{r}.html"), "w", encoding="utf-8") as f: f.write("\n".join(parts))
        with open(os.path.join(out, f"評分表_藥師{r}.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["文件代碼", "D1臨床正確性(1-5)", "D2完整性(1-5)", "D3機構一致性(1-5)", "D4直接可用性(1-5)",
                        "重大錯誤數", "次要錯誤數", "必要資訊得分合計", "必要資訊項目數", "需修改處數",
                        "整體判定(可直接使用/修改後可用/不可用)", "猜測是否使用RAG(是/否)", "3分以下之不符說明與其他意見"])
            for code in order:
                w.writerow([code, "", "", "", "", "", "", "", len(docs[code]["case"].get("required_info") or []), "", "", "", ""])
    print(f"✅ 盲測文件已產生：{out}（{len(docs)} 份文件 × {C.N_RATERS} 位藥師）")

# ── threshold：可用門檻達成分析（1.6.11、3.8.5）───────────────────────────────
def cmd_threshold(a):
    d = run_dir(a.tag); out = os.path.join(d, "blind")
    key = {k["code"]: k for k in jload(os.path.join(out, "代碼對照表_評分完成前勿開.json"), [])}
    if not key: sys.exit("找不到代碼對照表，請先執行 export-blind")
    votes = {}                                       # code -> [通過與否, ...]
    for r in range(1, C.N_RATERS + 1):
        path = os.path.join(out, f"評分表_藥師{r}.csv")
        if not os.path.exists(path): print(f"⚠ 缺少 {path}"); continue
        with open(path, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                try:
                    d1 = float(row["D1臨床正確性(1-5)"]); major = int(float(row["重大錯誤數"] or 0))
                except (ValueError, KeyError):
                    continue                         # 尚未填寫
                votes.setdefault(row["文件代碼"], []).append(d1 >= C.THRESHOLD_D1 and major == 0)
    rows, by_group = [], {}
    for code, k in key.items():
        v = votes.get(code, [])
        ok = sum(v) >= C.THRESHOLD_RATERS
        rows.append({"文件代碼": code, "案例": k["case_id"], "組別": k["group"], "模型": k["model_id"],
                     "RAG": "有" if k["rag"] else "無", "已評人數": len(v), "通過人數": sum(v), "達門檻": "是" if ok else "否"})
        g = by_group.setdefault((k["group"], k["model_id"], k["rag"]), [0, 0]); g[1] += 1; g[0] += ok
    with open(os.path.join(d, "threshold.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("組別 | 模型 | RAG | 達門檻文件數／文件數")
    for (grp, mid, rag), (ok, n) in sorted(by_group.items()):
        print(f"{grp} | {mid} | {'有' if rag else '無'} | {ok}/{n}")
    print(f"✅ 逐份結果：{d}/threshold.csv（式 3-12：達成率 = 達門檻文件數 / 該組文件數）")

# ── agreement：RQ4 E1 藥師與單一 GPT 裁判一致性（3.8.11）──────────────────────────
def _ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i]); r = [0.0] * len(xs); i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[i]]: j += 1
        for k in range(i, j + 1): r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r

def spearman(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if len(pairs) < 3: return None
    ra, rb = _ranks([p[0] for p in pairs]), _ranks([p[1] for p in pairs])
    ma, mb = statistics.mean(ra), statistics.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return round(num / den, 3) if den else None

def weighted_kappa(a, b, cats=(1, 2, 3, 4, 5)):
    """二次加權 Kappa（Cohen, 1968）；分數先四捨五入到 1–5 的整數。"""
    pairs = [(min(5, max(1, round(x))), min(5, max(1, round(y)))) for x, y in zip(a, b) if x is not None and y is not None]
    if len(pairs) < 3: return None
    k, n = len(cats), len(pairs); idx = {c: i for i, c in enumerate(cats)}
    obs = [[0] * k for _ in range(k)]
    for x, y in pairs: obs[idx[x]][idx[y]] += 1
    ra = [sum(row) for row in obs]; cb = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    w = lambda i, j: ((i - j) ** 2) / ((k - 1) ** 2)
    po = sum(w(i, j) * obs[i][j] for i in range(k) for j in range(k)) / n
    pe = sum(w(i, j) * ra[i] * cb[j] for i in range(k) for j in range(k)) / (n * n)
    return round(1 - po / pe, 3) if pe else None

def cmd_agreement(a):
    d = run_dir(a.tag); out = os.path.join(d, "blind")
    key = {k["code"]: k for k in jload(os.path.join(out, "代碼對照表_評分完成前勿開.json"), [])}
    if not key: sys.exit("找不到代碼對照表，請先執行 export-blind")
    dims = {"D1": "D1臨床正確性(1-5)", "D2": "D2完整性(1-5)", "D3": "D3機構一致性(1-5)", "D4": "D4直接可用性(1-5)"}
    ph = {}                                          # code -> {"D1": [..], ..., "pass": [..]}
    for r in range(1, C.N_RATERS + 1):
        path = os.path.join(out, f"評分表_藥師{r}.csv")
        if not os.path.exists(path): continue
        with open(path, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                try: vals = {dk: float(row[col]) for dk, col in dims.items()}; major = int(float(row["重大錯誤數"] or 0))
                except (ValueError, KeyError): continue
                rec = ph.setdefault(row["文件代碼"], {dk: [] for dk in dims} | {"pass": []})
                for dk in dims: rec[dk].append(vals[dk])
                rec["pass"].append(vals["D1"] >= C.THRESHOLD_D1 and major == 0)
    if not ph: sys.exit("藥師評分表尚未填寫")
    jd = {}                                          # (judge_id, case, model, rag) -> record
    for j in jl_read(os.path.join(d, "judge.jsonl")):
        jd[(j.get("judge_id", "gpt"), j["case_id"], j["model_id"], j["rag"])] = j
    codes = sorted(c for c in key if c in ph)
    def judge_vals(jid, dk):
        out_ = []
        for c in codes:
            k = key[c]; j = jd.get((jid, k["case_id"], k["model_id"], k["rag"]))
            out_.append(j.get(dk) if j else None)
        return out_
    def judge_pass(jid):
        out_ = []
        for c in codes:
            k = key[c]; j = jd.get((jid, k["case_id"], k["model_id"], k["rag"]))
            if not j or j.get("D1") is None: out_.append(None); continue
            majors = [x.get("major_errors") for x in j.get("rounds", []) if isinstance(x.get("major_errors"), (int, float))]
            out_.append(j["D1"] >= C.THRESHOLD_D1 and (statistics.median(majors) if majors else 0) == 0)
        return out_
    ph_mean = {dk: [statistics.mean(ph[c][dk]) for c in codes] for dk in dims}
    ph_pass = [sum(ph[c]["pass"]) >= C.THRESHOLD_RATERS for c in codes]
    rows = []
    jids = [j["id"] for j in C.JUDGE_MODELS]
    for jid in jids:
        for dk in dims:
            jv = judge_vals(jid, dk)
            rows.append({"比較": f"藥師平均 vs {jid}", "構面": dk, "Spearman": spearman(ph_mean[dk], jv),
                         "加權Kappa": weighted_kappa(ph_mean[dk], jv), "文件數": sum(v is not None for v in jv)})
        jp = judge_pass(jid); both = [(x, y) for x, y in zip(ph_pass, jp) if y is not None]
        rows.append({"比較": f"藥師 vs {jid}", "構面": "可用門檻判定一致比例",
                     "Spearman": None, "加權Kappa": None,
                     "文件數": f"{sum(x == y for x, y in both)}/{len(both)}"})
    if len(jids) >= 2:
        for dk in dims:
            a1, a2 = judge_vals(jids[0], dk), judge_vals(jids[1], dk)
            rows.append({"比較": f"{jids[0]} vs {jids[1]}", "構面": dk, "Spearman": spearman(a1, a2),
                         "加權Kappa": weighted_kappa(a1, a2), "文件數": sum(x is not None and y is not None for x, y in zip(a1, a2))})
    with open(os.path.join(d, "agreement.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    for r in rows: print(" | ".join("" if v is None else str(v) for v in r.values()))
    print(f"✅ RQ4 一致性結果：{d}/agreement.csv")

# ── 主程式 ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="DrugRAG 正式實驗流程")
    p.add_argument("step", choices=["freeze", "retrieve", "generate", "judge", "metrics", "summary", "export-blind", "threshold", "agreement"])
    p.add_argument("--tag", required=True, help="這次執行的名稱，例如 pretest 或 formal")
    p.add_argument("--cases", default="cases/cases_pretest.json")
    p.add_argument("--models", default="", help="只跑指定模型 id（逗號分隔），例如 gemma3,baichuan")
    p.add_argument("--case-ids", default="", help="retrieve：只取指定案例（逗號分隔）；all＝全部。cases_formal.json 預設只取 F07,F02,F05")
    p.add_argument("--force", action="store_true", help="retrieve：重新檢索已存在的案例")
    a = p.parse_args()
    {"freeze": cmd_freeze, "retrieve": cmd_retrieve, "generate": cmd_generate, "judge": cmd_judge,
     "metrics": cmd_metrics, "summary": cmd_summary, "export-blind": cmd_export_blind, "threshold": cmd_threshold, "agreement": cmd_agreement}[a.step](a)

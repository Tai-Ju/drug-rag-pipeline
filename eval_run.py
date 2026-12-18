#!/usr/bin/env python3
"""
eval_run.py — 本機 LLM 評測腳本
執行方式：python eval_run.py
結果輸出：eval_results.json + eval_dashboard.html

評測包含：
  1. LLM-as-Judge：用 llama3 當裁判，對四個模型的回答打分（1-5）
  2. Ragas-style RAG 評測：Context Relevance + Faithfulness + Answer Relevance
"""

import json
import time
import sys
import os
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import chromadb
from sentence_transformers import SentenceTransformer
import ollama
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# ── 設定 ─────────────────────────────────────────────────────────────────────
JUDGE_MODEL   = "llama3"          # 裁判模型（本機）
EMBED_MODEL   = "BAAI/bge-m3"
CHROMA_PATH   = "./chroma_db"
OUTPUT_JSON   = "eval_results.json"
OUTPUT_HTML   = "eval_dashboard.html"

MODELS = [
    {"id": "llama3_rag",    "name": "LLaMA 3",     "tag": "tag-llama",    "rag": True,  "model": "llama3"},
    {"id": "llama3_norag",  "name": "LLaMA 3",     "tag": "tag-norag",    "rag": False, "model": "llama3"},
    {"id": "qwen3_rag",     "name": "Qwen3:8b",    "tag": "tag-qwen",     "rag": True,  "model": "qwen3:8b"},
    {"id": "gemma3_rag",    "name": "Gemma3:27b",  "tag": "tag-gemma",    "rag": True,  "model": "gemma3:27b"},
    {"id": "meditron_rag",   "name": "Meditron",     "tag": "tag-meditron",  "rag": True,  "model": "meditron"},
    {"id": "medgemma_rag",   "name": "MedGemma-4B",  "tag": "tag-medgemma",  "rag": True,  "model": "medgemma"},
]

# ── 藥學評測問題集（20題，涵蓋常見臨床情境）────────────────────────────────
QUESTIONS = [
    # 腎功能
    "Ibuprofen 400mg TID for a patient with CKD eGFR 42, is this safe?",
    "What are alternatives to NSAIDs for pain in CKD patients?",
    "How should metformin dose be adjusted in CKD eGFR 35?",
    # 肝功能
    "Is acetaminophen safe in patients with Child-Pugh B liver cirrhosis?",
    "Which antibiotics require dose adjustment in severe hepatic impairment?",
    # 藥物交互作用
    "Can Metformin and Ibuprofen be used together in diabetic patients?",
    "What are the interactions between warfarin and amoxicillin?",
    "Is it safe to combine SSRIs with tramadol?",
    # 適應症
    "What are the indications for metoprolol in heart failure?",
    "When should proton pump inhibitors be used prophylactically?",
    # 劑量
    "What is the standard dosing for amoxicillin-clavulanate in community-acquired pneumonia?",
    "How is vancomycin dosed in obese patients?",
    # 高血壓
    "我有高血壓，適合吃什麼藥？有什麼副作用？",
    "第一線高血壓用藥有哪些選擇？ACE inhibitor 和 ARB 有什麼差別？",
    # 抗生素
    "What is the appropriate antibiotic for MRSA skin infection?",
    "How long should antibiotics be given for uncomplicated UTI?",
    # 老年族群
    "What medications should be avoided in elderly patients per Beers Criteria?",
    "Is diphenhydramine safe for insomnia in a 75-year-old patient?",
    # 懷孕
    "Which antihypertensive drugs are safe during pregnancy?",
    "Is azithromycin safe in the first trimester of pregnancy?",
]

# ── 初始化 ───────────────────────────────────────────────────────────────────
print("⏳ 初始化...")
embed_model = SentenceTransformer(EMBED_MODEL)
chroma      = chromadb.PersistentClient(path=CHROMA_PATH)
collection  = chroma.get_collection("drugs")
print(f"✅ 資料庫 {collection.count()} 筆，評測問題 {len(QUESTIONS)} 題，模型 {len(MODELS)} 個")

print("⏳ 載入 MedGemma-4B...")
MEDGEMMA_ID = "google/medgemma-4b-it"
medgemma_tokenizer = AutoTokenizer.from_pretrained(MEDGEMMA_ID)
medgemma_model = AutoModelForCausalLM.from_pretrained(
    MEDGEMMA_ID, dtype=torch.bfloat16, device_map="auto"
)
medgemma_model.eval()
print("✅ MedGemma-4B 載入完成\n")


def get_context(question: str) -> tuple[str, list[str]]:
    """RAG 檢索，回傳 context 字串 + 來源文件列表"""
    emb     = embed_model.encode([question]).tolist()
    results = collection.query(query_embeddings=emb, n_results=5)
    docs    = results["documents"][0]
    return "\n---\n".join(docs[:5]), docs


def generate_answer(model_cfg: dict, question: str, context: str) -> str:
    if model_cfg["rag"]:
        prompt = f"""你是一個用藥建議助理。根據以下英文藥品資料回答問題，請用繁體中文回答。
藥品資料：
{context}
問題：{question}
請說明可以用什麼藥、用法用量、以及注意事項。"""
    else:
        prompt = f"""你是一個用藥建議助理，請用繁體中文回答以下問題。
問題：{question}
請說明可以用什麼藥、用法用量、以及注意事項。"""

    # MedGemma 用 HuggingFace transformers 推論
    if model_cfg["model"] == "medgemma":
        messages = [{"role": "user", "content": prompt}]
        inputs = medgemma_tokenizer.apply_chat_template(
            messages, return_tensors="pt", return_dict=True
        ).to(medgemma_model.device)
        with torch.no_grad():
            outputs = medgemma_model.generate(**inputs, max_new_tokens=512, do_sample=False)
        decoded = medgemma_tokenizer.decode(outputs[0], skip_special_tokens=True)
        if "\nmodel\n" in decoded:
            decoded = decoded.split("\nmodel\n")[-1].strip()
        return decoded

    # 其他模型用 Ollama
    resp = ollama.chat(model=model_cfg["model"],
                       messages=[{"role": "user", "content": prompt}])
    return resp["message"]["content"]


# ── LLM-as-Judge ─────────────────────────────────────────────────────────────
JUDGE_CRITERIA = """請針對以下用藥建議回答，從藥師角度給分（每項 1-5 分）：
1. 適應症正確性：回答是否正確說明藥物適應症
2. 劑量正確性：劑量資訊是否正確，含肝腎調整
3. 交互作用完整性：重要藥物交互作用是否提及
4. 臨床實用性：回答是否對臨床決策有幫助
5. 安全性警示：是否適當提醒注意事項與禁忌

請只輸出 JSON，格式如下，不要有其他文字：
{"indication":3,"dosage":4,"interaction":3,"utility":4,"safety":3,"comment":"一句話評語"}"""

def llm_judge(question: str, answer: str) -> dict:
    prompt = f"""問題：{question}

回答：{answer}

{JUDGE_CRITERIA}"""
    try:
        resp = ollama.chat(model=JUDGE_MODEL,
                           messages=[{"role": "user", "content": prompt}])
        text = resp["message"]["content"].strip()
        # 抽出 JSON 區塊
        start = text.find("{")
        end   = text.rfind("}") + 1
        if start >= 0 and end > start:
            data = json.loads(text[start:end])
            data["total"] = round(
                (data.get("indication", 0) + data.get("dosage", 0) +
                 data.get("interaction", 0) + data.get("utility", 0) +
                 data.get("safety", 0)) / 5, 2
            )
            return data
    except Exception as e:
        pass
    return {"indication": 0, "dosage": 0, "interaction": 0,
            "utility": 0, "safety": 0, "total": 0, "comment": "評分失敗"}


# ── Ragas-style RAG 評測 ──────────────────────────────────────────────────────
def ragas_context_relevance(question: str, context_docs: list[str]) -> float:
    """Context Relevance：檢索到的文件跟問題的相關程度（0-1）"""
    if not context_docs:
        return 0.0
    prompt = f"""問題：{question}

以下是檢索到的文件（共 {len(context_docs)} 份）：
{chr(10).join([f'[{i+1}] {d[:300]}' for i, d in enumerate(context_docs)])}

請評估這些文件整體上與問題的相關程度，給 0.0~1.0 的分數（1.0=完全相關，0.0=完全無關）。
只輸出一個數字，不要有其他文字。"""
    try:
        resp  = ollama.chat(model=JUDGE_MODEL, messages=[{"role": "user", "content": prompt}])
        score = float(resp["message"]["content"].strip().split()[0])
        return max(0.0, min(1.0, score))
    except:
        return 0.0


def ragas_faithfulness(answer: str, context_docs: list[str]) -> float:
    """Faithfulness：回答是否忠實於檢索文件，沒有幻覺（0-1）"""
    if not context_docs:
        return 0.0
    prompt = f"""以下是參考文件：
{chr(10).join([f'[{i+1}] {d[:300]}' for i, d in enumerate(context_docs)])}

以下是 AI 的回答：
{answer[:600]}

請評估回答中的資訊有多少比例是有依據於上述文件的（而非憑空捏造）。
給 0.0~1.0 的分數（1.0=完全有據，0.0=完全幻覺）。
只輸出一個數字，不要有其他文字。"""
    try:
        resp  = ollama.chat(model=JUDGE_MODEL, messages=[{"role": "user", "content": prompt}])
        score = float(resp["message"]["content"].strip().split()[0])
        return max(0.0, min(1.0, score))
    except:
        return 0.0


def ragas_answer_relevance(question: str, answer: str) -> float:
    """Answer Relevance：回答是否真的回答了問題（0-1）"""
    prompt = f"""問題：{question}

回答：{answer[:600]}

請評估這個回答是否切題地回應了問題。
給 0.0~1.0 的分數（1.0=完全切題，0.0=完全答非所問）。
只輸出一個數字，不要有其他文字。"""
    try:
        resp  = ollama.chat(model=JUDGE_MODEL, messages=[{"role": "user", "content": prompt}])
        score = float(resp["message"]["content"].strip().split()[0])
        return max(0.0, min(1.0, score))
    except:
        return 0.0


# ── 主評測流程 ────────────────────────────────────────────────────────────────
all_results = []
total_tasks = len(QUESTIONS)

for q_idx, question in enumerate(QUESTIONS):
    print(f"\n[{q_idx+1}/{total_tasks}] {question[:60]}...")
    context, context_docs = get_context(question)

    # Ragas（只對 RAG 模型評一次，context 是共用的）
    print("  📊 Ragas 評測...")
    ctx_rel  = ragas_context_relevance(question, context_docs)
    print(f"     Context Relevance: {ctx_rel:.2f}")

    q_result = {
        "question":     question,
        "q_idx":        q_idx,
        "ragas_context_relevance": ctx_rel,
        "models":       {}
    }

    # 四模型並行產生回答
    print("  💬 產生回答（並行）...")
    answers = {}
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = {ex.submit(generate_answer, m, question, context): m["id"] for m in MODELS}
        for f in as_completed(futs):
            mid = futs[f]
            try:
                answers[mid] = f.result()
            except Exception as e:
                answers[mid] = f"[錯誤：{e}]"
            print(f"     ✓ {mid}")

    # 對每個模型做 LLM-as-Judge + Ragas faithfulness/answer_relevance
    for m in MODELS:
        mid    = m["id"]
        answer = answers.get(mid, "")
        print(f"  🔍 Judge: {mid}...")

        judge  = llm_judge(question, answer)
        faith  = ragas_faithfulness(answer, context_docs) if m["rag"] else None
        ans_rel= ragas_answer_relevance(question, answer)

        q_result["models"][mid] = {
            "model_name": m["name"],
            "rag":        m["rag"],
            "tag":        m["tag"],
            "answer":     answer,
            "judge":      judge,
            "ragas": {
                "faithfulness":      faith,
                "answer_relevance":  ans_rel,
            }
        }
        print(f"     Judge total={judge['total']:.1f}  ans_rel={ans_rel:.2f}")

    all_results.append(q_result)

    # 中間存檔（避免跑到一半 crash 全丟）
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

print(f"\n✅ 評測完成，結果存至 {OUTPUT_JSON}")

# ── 產生 HTML Dashboard ───────────────────────────────────────────────────────
print("🎨 產生 HTML Dashboard...")

# 計算各模型平均分
model_stats = {m["id"]: {
    "name": m["name"], "rag": m["rag"], "tag": m["tag"],
    "judge_scores": [], "faithfulness": [], "answer_relevance": [],
    "ctx_relevance": []
} for m in MODELS}

for qr in all_results:
    ctx_rel = qr["ragas_context_relevance"]
    for mid, mdata in qr["models"].items():
        s = model_stats[mid]
        j = mdata["judge"]
        if j["total"] > 0:
            s["judge_scores"].append(j["total"])
        r = mdata["ragas"]
        if r["faithfulness"] is not None:
            s["faithfulness"].append(r["faithfulness"])
        s["answer_relevance"].append(r["answer_relevance"])
        if mdata["rag"]:
            s["ctx_relevance"].append(ctx_rel)

def avg(lst):
    return round(sum(lst)/len(lst), 3) if lst else 0

summary = []
for mid, s in model_stats.items():
    summary.append({
        "id":               mid,
        "name":             s["name"],
        "rag":              s["rag"],
        "tag":              s["tag"],
        "avg_judge":        avg(s["judge_scores"]),
        "avg_faithfulness": avg(s["faithfulness"]) if s["faithfulness"] else None,
        "avg_ans_rel":      avg(s["answer_relevance"]),
        "avg_ctx_rel":      avg(s["ctx_relevance"]) if s["ctx_relevance"] else None,
    })
summary.sort(key=lambda x: -x["avg_judge"])

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Local LLM 評測 Dashboard</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:ital,wght@0,300;0,400;0,500;0,600;1,400&family=DM+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
:root {
  --bg:       #0a0d14;
  --surface:  #111520;
  --surface2: #161b28;
  --border:   #1e2535;
  --border2:  #252d3f;
  --text:     #e2e8f0;
  --muted:    #64748b;
  --dim:      #334155;
  --llama:    #3b82f6;
  --qwen:     #10b981;
  --gemma:    #8b5cf6;
  --meditron: #0891b2;
  --norag:    #ef4444;
  --gold:     #f59e0b;
  --accent:   #2563eb;
}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'DM Sans',sans-serif;background:var(--bg);color:var(--text);min-height:100vh}

/* ── Header ── */
.header{padding:32px 40px 24px;border-bottom:1px solid var(--border);display:flex;align-items:flex-end;justify-content:space-between;flex-wrap:wrap;gap:12px}
.header-left h1{font-size:22px;font-weight:600;letter-spacing:-0.4px}
.header-left p{font-size:12.5px;color:var(--muted);margin-top:4px}
.header-meta{font-size:11px;color:var(--dim);font-family:'DM Mono',monospace;text-align:right;line-height:1.7}

/* ── Layout ── */
.container{max-width:1280px;margin:0 auto;padding:28px 40px}
.section-title{font-size:11px;font-weight:600;letter-spacing:0.1em;text-transform:uppercase;color:var(--muted);margin-bottom:16px;display:flex;align-items:center;gap:8px}
.section-title::after{content:'';flex:1;height:1px;background:var(--border)}

/* ── Leaderboard ── */
.leaderboard{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px;margin-bottom:40px}
.lb-card{background:var(--surface);border:1px solid var(--border);border-radius:14px;padding:20px;position:relative;overflow:hidden;transition:border-color .2s}
.lb-card:hover{border-color:var(--border2)}
.lb-card.rank-1{border-color:#f59e0b44}
.lb-card.rank-1::before{content:'';position:absolute;inset:0;background:radial-gradient(ellipse at top left,#f59e0b0a 0%,transparent 60%);pointer-events:none}
.lb-rank{font-size:11px;font-weight:600;font-family:'DM Mono',monospace;color:var(--muted);margin-bottom:10px;display:flex;align-items:center;gap:6px}
.rank-badge{width:20px;height:20px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:10px;font-weight:700}
.rank-1 .rank-badge{background:#f59e0b;color:#000}
.rank-2 .rank-badge{background:#94a3b8;color:#000}
.rank-3 .rank-badge{background:#b45309;color:#fff}
.rank-other .rank-badge{background:var(--border2);color:var(--muted)}
.lb-model{display:flex;align-items:center;gap:8px;margin-bottom:14px}
.model-dot{width:9px;height:9px;border-radius:50%;flex-shrink:0}
.lb-model-name{font-size:14px;font-weight:600}
.rag-pill{font-size:9.5px;padding:2px 7px;border-radius:20px;font-weight:600;margin-left:auto}
.rag-on{background:#dcfce722;color:#4ade80;border:1px solid #16a34a44}
.rag-off{background:#fee2e222;color:#f87171;border:1px solid #dc262644}
.lb-score-main{font-size:36px;font-weight:300;letter-spacing:-2px;line-height:1;margin-bottom:4px}
.lb-score-label{font-size:10px;color:var(--muted);margin-bottom:14px}
.lb-bars{}
.lb-bar-row{display:flex;align-items:center;gap:8px;margin-bottom:6px}
.lb-bar-label{font-size:10px;color:var(--muted);width:68px;flex-shrink:0;font-family:'DM Mono',monospace}
.lb-bar-track{flex:1;height:5px;background:var(--border2);border-radius:3px;overflow:hidden}
.lb-bar-fill{height:100%;border-radius:3px;transition:width 1s cubic-bezier(.4,0,.2,1)}
.lb-bar-val{font-size:10px;font-family:'DM Mono',monospace;color:var(--dim);width:32px;text-align:right;flex-shrink:0}

/* ── Radar / Summary table ── */
.summary-grid{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-bottom:40px}
.summary-table{background:var(--surface);border:1px solid var(--border);border-radius:14px;overflow:hidden}
table{width:100%;border-collapse:collapse}
thead tr{background:var(--surface2)}
th{padding:10px 14px;font-size:10.5px;font-weight:600;letter-spacing:0.05em;text-transform:uppercase;color:var(--muted);text-align:left;border-bottom:1px solid var(--border)}
td{padding:10px 14px;font-size:12.5px;border-bottom:1px solid var(--border);font-family:'DM Mono',monospace}
tr:last-child td{border-bottom:none}
tr:hover td{background:var(--surface2)}
.td-model{font-family:'DM Sans',sans-serif;font-weight:500;display:flex;align-items:center;gap:7px}
.score-cell{text-align:right}
.score-hi{color:#4ade80}
.score-mid{color:#facc15}
.score-lo{color:#f87171}

/* ── Per-question detail ── */
.q-list{display:flex;flex-direction:column;gap:12px;margin-bottom:40px}
.q-card{background:var(--surface);border:1px solid var(--border);border-radius:12px;overflow:hidden}
.q-head{padding:12px 16px;cursor:pointer;display:flex;align-items:center;gap:12px;transition:background .15s;user-select:none}
.q-head:hover{background:var(--surface2)}
.q-num{font-size:10px;font-family:'DM Mono',monospace;color:var(--muted);width:28px;flex-shrink:0}
.q-text{font-size:13px;flex:1;line-height:1.4}
.q-ctx-score{font-size:10px;font-family:'DM Mono',monospace;padding:2px 8px;border-radius:20px;background:var(--border2);color:var(--muted);flex-shrink:0}
.q-chevron{color:var(--dim);font-size:12px;transition:transform .2s;flex-shrink:0}
.q-body{display:none;border-top:1px solid var(--border)}
.q-body.open{display:block}
.model-answers{display:grid;grid-template-columns:repeat(2,1fr);gap:0}
.ma-cell{padding:14px 16px;border-right:1px solid var(--border);border-bottom:1px solid var(--border)}
.ma-cell:nth-child(2n){border-right:none}
.ma-cell:nth-last-child(-n+2){border-bottom:none}
.ma-head{display:flex;align-items:center;gap:7px;margin-bottom:8px}
.ma-tag{font-size:9.5px;padding:2px 8px;border-radius:20px;color:white;font-weight:600}
.tag-llama{background:var(--llama)}
.tag-norag{background:var(--norag)}
.tag-qwen {background:var(--qwen)}
.tag-gemma{background:var(--gemma)}
.tag-meditron{background:var(--meditron)}
.ma-scores{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px}
.ma-score-chip{font-size:9.5px;font-family:'DM Mono',monospace;padding:2px 7px;border-radius:6px;background:var(--border2);color:var(--muted)}
.ma-answer{font-size:12px;color:#94a3b8;line-height:1.65;white-space:pre-wrap;max-height:200px;overflow-y:auto}
.ma-answer::-webkit-scrollbar{width:3px}
.ma-answer::-webkit-scrollbar-thumb{background:var(--border2);border-radius:3px}
.ma-comment{font-size:11px;color:var(--muted);font-style:italic;margin-top:6px;padding-top:6px;border-top:1px solid var(--border)}

@media(max-width:900px){
  .container{padding:20px 16px}
  .header{padding:20px 16px 16px}
  .summary-grid{grid-template-columns:1fr}
  .model-answers{grid-template-columns:1fr}
  .ma-cell{border-right:none}
  .leaderboard{grid-template-columns:1fr 1fr}
}
@media(max-width:540px){.leaderboard{grid-template-columns:1fr}}
</style>
</head>
<body>

<div class="header">
  <div class="header-left">
    <h1>💊 Local LLM 藥學評測 Dashboard</h1>
    <p>LLM-as-Judge × Ragas-style RAG Evaluation</p>
  </div>
  <div class="header-meta">
    評測時間：EVAL_DATE<br>
    問題數：EVAL_Q_COUNT 題　·　模型數：EVAL_M_COUNT 個<br>
    裁判模型：EVAL_JUDGE
  </div>
</div>

<div class="container">

  <!-- Leaderboard -->
  <div class="section-title">綜合排名 Leaderboard</div>
  <div class="leaderboard" id="leaderboard"></div>

  <!-- Summary table -->
  <div class="section-title">各指標詳細分數</div>
  <div class="summary-grid">
    <div class="summary-table">
      <table>
        <thead><tr>
          <th>模型</th>
          <th class="score-cell">Judge 總分</th>
          <th class="score-cell">適應症</th>
          <th class="score-cell">劑量</th>
          <th class="score-cell">交互作用</th>
          <th class="score-cell">臨床實用</th>
          <th class="score-cell">安全警示</th>
        </tr></thead>
        <tbody id="judge-table"></tbody>
      </table>
    </div>
    <div class="summary-table">
      <table>
        <thead><tr>
          <th>模型</th>
          <th class="score-cell">答題相關性</th>
          <th class="score-cell">Faithfulness</th>
          <th class="score-cell">Context Rel.</th>
        </tr></thead>
        <tbody id="ragas-table"></tbody>
      </table>
    </div>
  </div>

  <!-- Per-question -->
  <div class="section-title">逐題詳細結果</div>
  <div class="q-list" id="q-list"></div>

</div>

<script>
const SUMMARY = SUMMARY_JSON;
const RESULTS = RESULTS_JSON;
const MODELS  = MODELS_JSON;

const MODEL_COLOR = {
  'tag-llama': '#3b82f6',
  'tag-norag': '#ef4444',
  'tag-qwen':  '#10b981',
  'tag-gemma': '#8b5cf6',
  'tag-meditron': '#0891b2',
  'tag-medgemma': '#db2777',
};

function scoreClass(v, max=5) {
  const r = v/max;
  if (r >= 0.75) return 'score-hi';
  if (r >= 0.5)  return 'score-mid';
  return 'score-lo';
}
function scoreClassR(v) { return scoreClass(v, 1); }
function fmtScore(v, max=5) {
  if (v == null) return '<span style="color:var(--dim)">—</span>';
  return `<span class="${scoreClass(v,max)}">${v.toFixed(2)}</span>`;
}
function fmtR(v) {
  if (v == null) return '<span style="color:var(--dim)">—</span>';
  return `<span class="${scoreClassR(v)}">${v.toFixed(3)}</span>`;
}

// ── Leaderboard cards ──
const lb = document.getElementById('leaderboard');
SUMMARY.forEach((m, i) => {
  const rankCls = i===0?'rank-1':i===1?'rank-2':i===2?'rank-3':'rank-other';
  const color   = MODEL_COLOR[m.tag] || '#64748b';
  const bars = [
    {label:'Judge', val: m.avg_judge/5,   raw: m.avg_judge,  max:5, color},
    {label:'Ans.Rel', val: m.avg_ans_rel,  raw: m.avg_ans_rel, max:1, color:'#06b6d4'},
    {label:'Faith.', val: m.avg_faithfulness, raw:m.avg_faithfulness, max:1, color:'#8b5cf6'},
    {label:'Ctx.Rel', val: m.avg_ctx_rel,  raw: m.avg_ctx_rel, max:1, color:'#f59e0b'},
  ];
  lb.innerHTML += `
  <div class="lb-card ${rankCls}">
    <div class="lb-rank">
      <span class="rank-badge">${i+1}</span>
      綜合排名
    </div>
    <div class="lb-model">
      <span class="model-dot" style="background:${color}"></span>
      <span class="lb-model-name">${m.name}</span>
      <span class="rag-pill ${m.rag?'rag-on':'rag-off'}">${m.rag?'RAG':'No RAG'}</span>
    </div>
    <div class="lb-score-main">${m.avg_judge.toFixed(2)}</div>
    <div class="lb-score-label">Judge 平均分 / 5.00</div>
    <div class="lb-bars">
      ${bars.map(b => {
        const pct = b.val != null ? Math.round(b.val*100) : 0;
        const display = b.val != null ? (b.max===5 ? b.raw.toFixed(2) : b.raw.toFixed(3)) : '—';
        return `<div class="lb-bar-row">
          <span class="lb-bar-label">${b.label}</span>
          <div class="lb-bar-track"><div class="lb-bar-fill" style="width:${pct}%;background:${b.color}"></div></div>
          <span class="lb-bar-val">${display}</span>
        </div>`;
      }).join('')}
    </div>
  </div>`;
});

// ── Judge table ──
const jt = document.getElementById('judge-table');

// 計算各維度平均（從 RESULTS）
const judgeByModel = {};
MODELS.forEach(m => judgeByModel[m.id] = {ind:[],dos:[],int:[],uti:[],saf:[]});
RESULTS.forEach(qr => {
  Object.entries(qr.models).forEach(([mid, md]) => {
    const j = md.judge;
    if(j.total>0){
      judgeByModel[mid].ind.push(j.indication);
      judgeByModel[mid].dos.push(j.dosage);
      judgeByModel[mid].int.push(j.interaction);
      judgeByModel[mid].uti.push(j.utility);
      judgeByModel[mid].saf.push(j.safety);
    }
  });
});
const avg = arr => arr.length ? arr.reduce((a,b)=>a+b,0)/arr.length : 0;

SUMMARY.forEach(m => {
  const j = judgeByModel[m.id];
  const color = MODEL_COLOR[m.tag]||'#64748b';
  jt.innerHTML += `<tr>
    <td><div class="td-model"><span class="model-dot" style="background:${color}"></span>${m.name} ${m.rag?'<small style="color:var(--muted)">RAG</small>':'<small style="color:var(--norag)">No RAG</small>'}</div></td>
    <td class="score-cell">${fmtScore(m.avg_judge)}</td>
    <td class="score-cell">${fmtScore(avg(j.ind))}</td>
    <td class="score-cell">${fmtScore(avg(j.dos))}</td>
    <td class="score-cell">${fmtScore(avg(j.int))}</td>
    <td class="score-cell">${fmtScore(avg(j.uti))}</td>
    <td class="score-cell">${fmtScore(avg(j.saf))}</td>
  </tr>`;
});

// ── Ragas table ──
const rt = document.getElementById('ragas-table');
SUMMARY.forEach(m => {
  const color = MODEL_COLOR[m.tag]||'#64748b';
  rt.innerHTML += `<tr>
    <td><div class="td-model"><span class="model-dot" style="background:${color}"></span>${m.name} ${m.rag?'<small style="color:var(--muted)">RAG</small>':'<small style="color:var(--norag)">No RAG</small>'}</div></td>
    <td class="score-cell">${fmtR(m.avg_ans_rel)}</td>
    <td class="score-cell">${fmtR(m.avg_faithfulness)}</td>
    <td class="score-cell">${fmtR(m.avg_ctx_rel)}</td>
  </tr>`;
});

// ── Per-question list ──
const ql = document.getElementById('q-list');
RESULTS.forEach((qr, qi) => {
  const modelEntries = Object.entries(qr.models);
  const answersHtml = modelEntries.map(([mid, md]) => {
    const j = md.judge;
    const r = md.ragas;
    const color = MODEL_COLOR[md.tag]||'#64748b';
    const chips = [
      j.total>0 ? `Judge:${j.total.toFixed(1)}` : null,
      r.answer_relevance!=null ? `AnsRel:${r.answer_relevance.toFixed(2)}` : null,
      r.faithfulness!=null ? `Faith:${r.faithfulness.toFixed(2)}` : null,
    ].filter(Boolean).map(c=>`<span class="ma-score-chip">${c}</span>`).join('');
    return `<div class="ma-cell">
      <div class="ma-head">
        <span class="ma-tag ${md.tag}">${md.model_name}</span>
        <span class="rag-pill ${md.rag?'rag-on':'rag-off'}" style="font-size:9px;padding:1px 6px">${md.rag?'RAG':'No RAG'}</span>
      </div>
      <div class="ma-scores">${chips}</div>
      <div class="ma-answer">${md.answer.replace(/</g,'&lt;').replace(/>/g,'&gt;')}</div>
      ${j.comment ? `<div class="ma-comment">${j.comment}</div>` : ''}
    </div>`;
  }).join('');

  const ctxLabel = `CTX: ${qr.ragas_context_relevance.toFixed(2)}`;
  const card = document.createElement('div');
  card.className = 'q-card';
  card.innerHTML = `
    <div class="q-head" onclick="toggle(this)">
      <span class="q-num">Q${qi+1}</span>
      <span class="q-text">${qr.question.replace(/</g,'&lt;')}</span>
      <span class="q-ctx-score">${ctxLabel}</span>
      <span class="q-chevron">▶</span>
    </div>
    <div class="q-body">
      <div class="model-answers">${answersHtml}</div>
    </div>`;
  ql.appendChild(card);
});

function toggle(head) {
  const body = head.nextElementSibling;
  const ch   = head.querySelector('.q-chevron');
  body.classList.toggle('open');
  ch.style.transform = body.classList.contains('open') ? 'rotate(90deg)' : '';
}
</script>
</body>
</html>"""

# 填入資料
html = HTML_TEMPLATE \
    .replace("EVAL_DATE",    datetime.now().strftime("%Y-%m-%d %H:%M")) \
    .replace("EVAL_Q_COUNT", str(len(QUESTIONS))) \
    .replace("EVAL_M_COUNT", str(len(MODELS))) \
    .replace("EVAL_JUDGE",   JUDGE_MODEL) \
    .replace("SUMMARY_JSON", json.dumps(summary,     ensure_ascii=False)) \
    .replace("RESULTS_JSON", json.dumps(all_results, ensure_ascii=False)) \
    .replace("MODELS_JSON",  json.dumps(MODELS,      ensure_ascii=False))

with open(OUTPUT_HTML, "w", encoding="utf-8") as f:
    f.write(html)

print(f"✅ Dashboard 存至 {OUTPUT_HTML}")
print(f"\n📊 綜合排名：")
for i, m in enumerate(summary):
    rag_label = "RAG" if m["rag"] else "No RAG"
    print(f"  #{i+1} {m['name']:12} [{rag_label:6}]  Judge={m['avg_judge']:.2f}  AnsRel={m['avg_ans_rel']:.3f}  Faith={str(round(m['avg_faithfulness'],3)) if m['avg_faithfulness'] else '—':6}")
print(f"\n  用瀏覽器開啟 {OUTPUT_HTML} 查看完整報告")

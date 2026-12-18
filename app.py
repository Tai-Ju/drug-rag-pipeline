# -*- coding: utf-8 -*-
"""
DrugRAG 展示介面（論文 3.4.1）。
檢索、提示詞與生成參數全部呼叫 rag_core.py，和正式實驗 run_experiment.py 是同一套流程。
這裡的自由文字輸入只供展示與測試，結果不納入正式實驗資料（3.4.2）；
為了縮短等待，展示介面讓多個模型同時生成，所以這裡的秒數不能當效能數據（3.4.6）。
"""
from flask import Flask, request, jsonify, render_template_string
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import experiment_config as C
import rag_core as R

app = Flask(__name__)

R.init()
_MODELS = {m["id"]: m for m in C.LOCAL_MODELS}
# 介面上六張卡片的順序：(模型 id, 是否使用 RAG)
# 正式實驗 4 個模型（表 3-8）；展示介面放 4 個 +RAG 與 2 個無 RAG 對照
APP_SLOTS = [("qwen3", True), ("qwen3", False), ("gemma3", True),
             ("gemma3", False), ("medgemma", True), ("baichuan", True)]

UNAVAILABLE = {}
if _MODELS["medgemma"]["backend"] == "transformers":
  print("⏳ 載入 MedGemma 27B（Transformers）...")
  try:
    R.hf_load(_MODELS["medgemma"]["model"])
    print("✅ MedGemma 27B 載入完成")
  except Exception as e:   # 例如 Hugging Face 權限未開通（gated repo）；其他模型照常運作
    UNAVAILABLE["medgemma"] = str(e).splitlines()[0][:200]
    print("⚠️ MedGemma 27B 無法載入，介面上該卡片會顯示提示：", UNAVAILABLE["medgemma"])

SOURCE_BADGE = {
    'FDA Label': 'badge-fda',
    'RxNorm': 'badge-rxnorm',
    'FDA Adverse Events': 'badge-adverse',
    'PubMed': 'badge-pubmed',
    'FDA Safety': 'badge-safety',
    'FDA Approved Drugs': 'badge-approved',
    'WHO Essential Medicines': 'badge-who',
    'Clinical Guideline (open)': 'badge-guideline',
    'Taiwan TFDA Drug Label Index': 'badge-tfda',
    'Taiwan TFDA Drug Label Fulltext': 'badge-tfda',
    'Taiwan TFDA License Open Data': 'badge-tfdalic',
    'Taiwan NHI Drug Formulary': 'badge-nhi'
}

HTML = '''
<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>地端用藥建議系統</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=DM+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
:root {
  --sidebar-w: 240px;
  --sidebar-bg: #0f1117;
  --sidebar-border: #1e2130;
  --main-bg: #ffffff;
  --accent: #2563eb;
  --accent-light: #dbeafe;
  --text-primary: #0f172a;
  --text-secondary: #64748b;
  --text-muted: #94a3b8;
  --border: #e2e8f0;
  --surface: #f8fafc;
  --surface-2: #f1f5f9;
  --radius: 10px;
  --model-llama: #2563eb;
  --model-qwen: #059669;
  --model-gemma: #7c3aed;
  --model-norag: #dc2626;
  --model-meditron: #0891b2;
  --model-medgemma: #db2777;
  --model-baichuan: #ca8a04;
}

* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: "DM Sans", sans-serif; background: var(--main-bg); color: var(--text-primary); display: flex; height: 100vh; overflow: hidden; }

.sidebar {
  width: var(--sidebar-w); flex-shrink: 0; background: var(--sidebar-bg);
  display: flex; flex-direction: column; border-right: 1px solid var(--sidebar-border); overflow: hidden;
}
.sidebar-logo { padding: 20px 18px 14px; border-bottom: 1px solid var(--sidebar-border); }
.sidebar-logo .logo-mark { display: flex; align-items: center; gap: 8px; }
.logo-icon { width: 28px; height: 28px; background: var(--accent); border-radius: 7px; display: flex; align-items: center; justify-content: center; font-size: 14px; flex-shrink: 0; }
.logo-text { font-size: 13px; font-weight: 600; color: #ffffff; letter-spacing: -0.2px; }
.logo-sub { font-size: 10px; color: #4a5568; margin-top: 1px; font-weight: 400; }

.sidebar-section { padding: 14px 10px 6px; }
.sidebar-label { font-size: 10px; font-weight: 600; letter-spacing: 0.08em; color: #4a5568; text-transform: uppercase; padding: 0 8px; margin-bottom: 4px; }
.sidebar-item { display: flex; align-items: center; gap: 9px; padding: 7px 10px; border-radius: 7px; font-size: 12.5px; color: #94a3b8; cursor: pointer; transition: all 0.15s; user-select: none; }
.sidebar-item:hover { background: #1a1f2e; color: #e2e8f0; }
.sidebar-item.active { background: #1e2a45; color: #93c5fd; }
.sidebar-item .si-dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }

.sidebar-models { padding: 10px; border-top: 1px solid var(--sidebar-border); margin-top: auto; }
.sidebar-models-title { font-size: 10px; font-weight: 600; letter-spacing: 0.08em; color: #4a5568; text-transform: uppercase; padding: 0 8px; margin-bottom: 8px; }
.model-pill { display: flex; align-items: center; gap: 8px; padding: 6px 10px; border-radius: 7px; margin-bottom: 2px; font-size: 11.5px; color: #94a3b8; }
.model-pip { width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; }

.sidebar-footer { padding: 12px 16px; border-top: 1px solid var(--sidebar-border); font-size: 10px; color: #374151; line-height: 1.5; }

.main { flex: 1; display: flex; flex-direction: column; overflow: hidden; }
.topbar { padding: 14px 28px; border-bottom: 1px solid var(--border); display: flex; align-items: center; gap: 16px; flex-shrink: 0; }
.topbar-title { font-size: 14px; font-weight: 600; color: var(--text-primary); }
.topbar-pills { display: flex; gap: 6px; margin-left: auto; }
.source-chip { font-size: 10.5px; padding: 3px 9px; border-radius: 20px; border: 1px solid var(--border); color: var(--text-secondary); background: var(--surface); font-weight: 500; }
.source-chip.active { background: var(--accent); color: white; border-color: var(--accent); }

.scroll-area { flex: 1; overflow-y: auto; padding: 0 28px 24px; }
.scroll-area::-webkit-scrollbar { width: 5px; }
.scroll-area::-webkit-scrollbar-track { background: transparent; }
.scroll-area::-webkit-scrollbar-thumb { background: var(--border); border-radius: 10px; }

.welcome { display: flex; flex-direction: column; align-items: center; justify-content: center; min-height: 60vh; text-align: center; padding: 40px 20px; }
.welcome-icon { font-size: 36px; margin-bottom: 16px; }
.welcome h2 { font-size: 22px; font-weight: 600; color: var(--text-primary); margin-bottom: 8px; }
.welcome p { font-size: 13.5px; color: var(--text-secondary); max-width: 440px; line-height: 1.6; }
.quick-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; margin-top: 28px; max-width: 520px; width: 100%; }
.quick-card { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 12px 14px; cursor: pointer; text-align: left; transition: all 0.15s; }
.quick-card:hover { border-color: var(--accent); background: var(--accent-light); }
.quick-card .qc-label { font-size: 11px; font-weight: 600; color: var(--accent); margin-bottom: 3px; }
.quick-card .qc-text { font-size: 11.5px; color: var(--text-secondary); line-height: 1.4; }

.query-block { padding: 28px 0 0; }
.query-label { font-size: 10px; font-weight: 600; color: var(--text-muted); letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 8px; }
.query-bubble { display: inline-block; background: var(--sidebar-bg); color: #e2e8f0; border-radius: 12px 12px 12px 3px; padding: 12px 16px; font-size: 14px; line-height: 1.6; max-width: 680px; }

.loading-block { padding: 20px 0; display: none; }
.loading-row { display: flex; align-items: center; gap: 10px; margin-bottom: 8px; }
.loading-model-tag { font-size: 10.5px; font-weight: 600; padding: 3px 9px; border-radius: 20px; color: white; }
.shimmer { height: 12px; border-radius: 6px; background: linear-gradient(90deg, var(--surface-2) 25%, var(--border) 50%, var(--surface-2) 75%); background-size: 200% 100%; animation: shimmer 1.4s infinite; flex: 1; }
.shimmer.sm { height: 10px; width: 60%; }
@keyframes shimmer { 0%{background-position:200% 0} 100%{background-position:-200% 0} }

.results-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 14px; padding: 20px 0; }
.result-card { border: 1px solid var(--border); border-radius: 12px; overflow: hidden; transition: box-shadow 0.2s; }
.result-card:hover { box-shadow: 0 4px 16px rgba(0,0,0,0.06); }
.rc-head { display: flex; align-items: center; gap: 8px; padding: 11px 14px; background: var(--surface); border-bottom: 1px solid var(--border); }
.rc-model-tag { font-size: 10.5px; font-weight: 600; padding: 3px 9px; border-radius: 20px; color: white; }
.tag-llama { background: var(--model-llama); }
.tag-qwen  { background: var(--model-qwen); }
.tag-gemma { background: var(--model-gemma); }
.tag-norag { background: var(--model-norag); }
.tag-meditron { background: var(--model-meditron); }
.tag-medgemma { background: var(--model-medgemma); }
.tag-baichuan { background: var(--model-baichuan); }
.rc-rag-badge { font-size: 10px; padding: 2px 7px; border-radius: 20px; font-weight: 500; }
.rc-rag-badge.on  { background: #dcfce7; color: #15803d; border: 1px solid #bbf7d0; }
.rc-rag-badge.off { background: #fee2e2; color: #b91c1c; border: 1px solid #fecaca; }
.rc-body { padding: 14px; }
.rc-answer { font-size: 13.5px; color: var(--text-primary); line-height: 1.75; white-space: pre-wrap; margin-bottom: 12px; font-family: "DM Sans", sans-serif; }
.rc-sources { border-top: 1px solid var(--border); padding-top: 10px; }
.rc-sources-title { font-size: 10px; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: var(--text-muted); margin-bottom: 7px; }
.src-row { display: flex; align-items: center; gap: 7px; padding: 4px 0; border-bottom: 1px solid var(--surface-2); font-size: 11.5px; color: var(--text-secondary); }
.src-row:last-child { border-bottom: none; }
.src-tag { font-size: 9.5px; padding: 2px 7px; border-radius: 20px; color: white; font-weight: 600; white-space: nowrap; flex-shrink: 0; }
.badge-fda      { background: #2563eb; }
.badge-rxnorm   { background: #059669; }
.badge-adverse  { background: #ea580c; }
.badge-pubmed   { background: #7c3aed; }
.badge-safety   { background: #dc2626; }
.badge-approved { background: #0891b2; }
.badge-who      { background: #4338ca; }
.badge-tfda     { background: #0d9488; }
.badge-tfdalic  { background: #16a34a; }
.badge-nhi      { background: #ca8a04; }
.badge-guideline { background: #64748b; }

.input-bar { padding: 14px 28px; border-top: 1px solid var(--border); flex-shrink: 0; background: white; }
.input-inner { display: flex; align-items: flex-end; gap: 10px; border: 1.5px solid var(--border); border-radius: 12px; padding: 10px 12px; transition: border-color 0.2s; background: white; }
.input-inner:focus-within { border-color: var(--accent); }
#question { flex: 1; border: none; outline: none; resize: none; font-family: "DM Sans", sans-serif; font-size: 13.5px; color: var(--text-primary); max-height: 120px; min-height: 22px; line-height: 1.5; background: transparent; }
#question::placeholder { color: var(--text-muted); }
.send-btn { width: 34px; height: 34px; border-radius: 8px; background: var(--accent); border: none; cursor: pointer; display: flex; align-items: center; justify-content: center; flex-shrink: 0; transition: background 0.15s; color: white; font-size: 15px; }
.send-btn:hover { background: #1d4ed8; }
.send-btn:disabled { background: var(--border); cursor: not-allowed; }
.input-hint { font-size: 10.5px; color: var(--text-muted); margin-top: 7px; text-align: center; }
.disclaimer-bar { display: flex; align-items: center; gap: 8px; background: #fffbeb; border: 1px solid #fde68a; border-radius: 8px; padding: 8px 12px; font-size: 11.5px; color: #92400e; margin-top: 16px; }

@media (max-width: 900px) {
  .sidebar { display: none; }
  .results-grid { grid-template-columns: 1fr; }
  .scroll-area { padding: 0 16px 20px; }
  .topbar { padding: 12px 16px; }
  .input-bar { padding: 10px 16px; }
  .quick-grid { grid-template-columns: 1fr; }
}
</style>
</head>
<body>

<aside class="sidebar">
  <div class="sidebar-logo">
    <div class="logo-mark">
      <div class="logo-icon">💊</div>
      <div>
        <div class="logo-text">地端用藥系統</div>
        <div class="logo-sub">Local RAG · Pharmacy AI</div>
      </div>
    </div>
  </div>
  <div class="sidebar-section">
    <div class="sidebar-label">資料來源</div>
    <div class="sidebar-item active"><span class="si-dot" style="background:#2563eb"></span> FDA Label</div>
    <div class="sidebar-item"><span class="si-dot" style="background:#7c3aed"></span> PubMed</div>
    <div class="sidebar-item"><span class="si-dot" style="background:#dc2626"></span> FDA Safety</div>
    <div class="sidebar-item"><span class="si-dot" style="background:#0891b2"></span> FDA Approved</div>
    <div class="sidebar-item"><span class="si-dot" style="background:#4338ca"></span> WHO Essential</div>
    <div class="sidebar-item"><span class="si-dot" style="background:#ea580c"></span> FDA Adverse Events</div>
    <div class="sidebar-item"><span class="si-dot" style="background:#059669"></span> RxNorm</div>
    <div class="sidebar-item"><span class="si-dot" style="background:#0d9488"></span> 台灣 TFDA 仿單</div>
    <div class="sidebar-item"><span class="si-dot" style="background:#16a34a"></span> 台灣藥品許可證</div>
    <div class="sidebar-item"><span class="si-dot" style="background:#ca8a04"></span> 台灣健保藥品</div>
    <div class="sidebar-item"><span class="si-dot" style="background:#64748b"></span> 臨床指引</div>
  </div>
  <div class="sidebar-models">
    <div class="sidebar-models-title">模型</div>
    <div class="model-pill"><span class="model-pip" style="background:var(--model-qwen)"></span> Qwen3 8B <span style="margin-left:auto;font-size:10px;color:#374151">+ RAG</span></div>
    <div class="model-pill"><span class="model-pip" style="background:var(--model-qwen)"></span> Qwen3 8B <span style="margin-left:auto;font-size:10px;color:#374151">No RAG</span></div>
    <div class="model-pill"><span class="model-pip" style="background:var(--model-gemma)"></span> Gemma 3 27B <span style="margin-left:auto;font-size:10px;color:#374151">+ RAG</span></div>
    <div class="model-pill"><span class="model-pip" style="background:var(--model-gemma)"></span> Gemma 3 27B <span style="margin-left:auto;font-size:10px;color:#374151">No RAG</span></div>
    <div class="model-pill"><span class="model-pip" style="background:var(--model-medgemma)"></span> MedGemma 27B <span style="margin-left:auto;font-size:10px;color:#374151">+ RAG</span></div>
    <div class="model-pill"><span class="model-pip" style="background:var(--model-baichuan)"></span> Baichuan-M2 32B <span style="margin-left:auto;font-size:10px;color:#374151">+ RAG</span></div>
  </div>
  <div class="sidebar-footer">126,801 筆藥品資料<br>本機推理 · 無資料外傳</div>
</aside>

<div class="main">
  <div class="topbar">
    <span class="topbar-title">用藥建議查詢</span>
    <div class="topbar-pills">
      <span class="source-chip active">六模型比較</span>
      <span class="source-chip">RAG 增強</span>
      <span class="source-chip">126,801 筆</span>
    </div>
  </div>

  <div class="scroll-area" id="scroll-area">
    <div class="welcome" id="welcome">
      <div class="welcome-icon">🔬</div>
      <h2>詢問任何用藥問題</h2>
      <p>系統將同時使用 Qwen3 8B、Gemma 3 27B、MedGemma 27B、Baichuan-M2 32B 四個模型搭配 RAG 檢索，並附上無 RAG 對照組，回答以繁體中文呈現。</p>
      <div class="quick-grid">
        <div class="quick-card" onclick="setQ(\'我有高血壓，適合吃什麼藥？有什麼副作用？\')">
          <div class="qc-label">高血壓用藥</div>
          <div class="qc-text">高血壓適合用藥與副作用說明</div>
        </div>
        <div class="quick-card" onclick="setQ(\'Ibuprofen 400mg TID for a patient with CKD eGFR 42, is this safe?\')">
          <div class="qc-label">CKD 用藥安全</div>
          <div class="qc-text">Ibuprofen 在 CKD eGFR 42 是否安全</div>
        </div>
        <div class="quick-card" onclick="setQ(\'Can Metformin and Ibuprofen be used together in diabetic patients?\')">
          <div class="qc-label">藥物交互作用</div>
          <div class="qc-text">Metformin + Ibuprofen 糖尿病患者併用</div>
        </div>
        <div class="quick-card" onclick="setQ(\'What are alternatives to NSAIDs for pain in CKD patients?\')">
          <div class="qc-label">CKD 止痛替代</div>
          <div class="qc-text">CKD 患者 NSAIDs 替代方案</div>
        </div>
      </div>
    </div>
    <div id="convo" style="padding-bottom:8px"></div>
  </div>

  <div class="input-bar">
    <div class="input-inner">
      <textarea id="question" rows="1"
        placeholder="輸入症狀或臨床問題…（Enter 送出，Shift+Enter 換行）"
        oninput="autoResize(this)" onkeydown="handleKey(event)"></textarea>
      <button class="send-btn" id="btn" onclick="ask()" title="送出">&#10148;</button>
    </div>
    <div class="input-hint">⚠️ 本系統僅供參考，臨床決策請諮詢醫師或藥師</div>
  </div>
</div>

<script>
function setQ(q) {
  const el = document.getElementById("question");
  el.value = q; autoResize(el);
  document.getElementById("welcome").style.display = "none";
}
function autoResize(el) {
  el.style.height = "auto";
  el.style.height = Math.min(el.scrollHeight, 120) + "px";
}
function handleKey(e) {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(); }
}

const MODEL_META = [
  { label: "Qwen3 8B",        cls: "tag-qwen",     rag: true },
  { label: "Qwen3 8B",        cls: "tag-norag",    rag: false },
  { label: "Gemma 3 27B",     cls: "tag-gemma",    rag: true },
  { label: "Gemma 3 27B",     cls: "tag-norag",    rag: false },
  { label: "MedGemma 27B",    cls: "tag-medgemma", rag: true },
  { label: "Baichuan-M2 32B", cls: "tag-baichuan", rag: true },
];

async function ask() {
  const q = document.getElementById("question").value.trim();
  if (!q) return;
  document.getElementById("welcome").style.display = "none";
  document.getElementById("btn").disabled = true;
  const el = document.getElementById("question");
  el.value = ""; autoResize(el);

  const convo = document.getElementById("convo");
  const qBlock = document.createElement("div");
  qBlock.className = "query-block";
  qBlock.innerHTML = `<div class="query-label">你的問題</div><div class="query-bubble">${escHtml(q)}</div>`;
  convo.appendChild(qBlock);

  const status = document.createElement("div");
  status.style.cssText = "padding:10px 0 0;color:#64748b;font-size:12px;";
  status.textContent = "🔎 檢索資料庫中…";
  convo.appendChild(status);

  const grid = document.createElement("div");
  grid.className = "results-grid";
  const bodies = MODEL_META.map(m => {
    const card = document.createElement("div");
    card.className = "result-card";
    card.innerHTML = `
      <div class="rc-head">
        <span class="rc-model-tag ${m.cls}">${m.label}</span>
        <span class="rc-rag-badge ${m.rag ? "on" : "off"}">${m.rag ? "✓ RAG" : "✗ 無 RAG"}</span>
        <span class="rc-time" style="margin-left:auto;font-size:11px;color:#94a3b8"></span>
      </div>
      <div class="rc-body"><div class="shimmer"></div><div class="shimmer sm" style="margin-top:8px"></div></div>`;
    grid.appendChild(card);
    return card;
  });
  convo.appendChild(grid);
  scrollBottom();

  async function post(url, body) {
    const res = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
    if (!res.ok) throw new Error("HTTP " + res.status);
    return res.json();
  }

  try {
    const t0 = performance.now();
    const ret = await post("/retrieve", {question: q});
    status.textContent = "🔎 檢索完成（" + ((performance.now() - t0) / 1000).toFixed(1) + " 秒），各模型生成中…";

    await Promise.all(MODEL_META.map(async (m, i) => {
      const card = bodies[i];
      const body = card.querySelector(".rc-body");
      try {
        const r = await post("/ask_one", {idx: i, question: q, context: m.rag ? ret.context : null});
        const srcsHtml = m.rag ? `
          <div class="rc-sources">
            <div class="rc-sources-title">參考來源</div>
            ${ret.sources.map(s => `<div class="src-row"><span class="src-tag ${s.badge}">${s.source}</span></div>`).join("")}
          </div>` : "";
        body.innerHTML = `<div class="rc-answer">${escHtml(r.answer)}</div>${srcsHtml}`;
        card.querySelector(".rc-time").textContent = r.seconds + " 秒";
      } catch (e) {
        body.innerHTML = `<div class="rc-answer" style="color:#dc2626">查詢失敗：${escHtml(e.message)}</div>`;
      }
    }));
    status.remove();
    const disc = document.createElement("div");
    disc.className = "disclaimer-bar";
    disc.innerHTML = "⚠️ AI 回答僅供參考，實際用藥請以原始藥品仿單及醫師、藥師指示為準。";
    convo.appendChild(disc);
  } catch(e) {
    grid.remove();
    status.style.color = "#dc2626";
    status.textContent = "查詢失敗：" + e.message;
  }
  document.getElementById("btn").disabled = false;
  scrollBottom();
}

function scrollBottom() {
  const sa = document.getElementById("scroll-area");
  setTimeout(() => sa.scrollTop = sa.scrollHeight, 50);
}
function escHtml(s) {
  return s.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}
</script>
</body>
</html>
'''


def _sources(evidence):
    return [{"source": s, "badge": SOURCE_BADGE.get(s, "badge-fda")} for s in R.source_list(evidence)]


def _run_model(idx: int, question: str, evidence) -> str:
    model_id, rag = APP_SLOTS[idx]
    if model_id in UNAVAILABLE:
        return f"⚠️ {_MODELS[model_id]['name']} 目前無法使用：{UNAVAILABLE[model_id]}"
    prompt = R.build_prompt(question, evidence if rag else None)
    return R.generate(_MODELS[model_id], prompt)["output"]


@app.route('/')
def index():
    return render_template_string(HTML.replace('126,801', f"{R.init()['total']:,}"))


@app.route('/retrieve', methods=['POST'])
def retrieve():
    """只做檢索（一次），回傳證據片段給前端，前端再分別向各模型提問。"""
    r = R.retrieve(request.json['question'])
    print(f"🔎 檢索完成 {r['seconds']}s｜英文關鍵詞：{r['log']['english_keywords']}")
    return jsonify({'context': r['evidence'], 'sources': _sources(r['evidence'])})


@app.route('/ask_one', methods=['POST'])
def ask_one():
    """單一模型作答；哪個模型先好，前端就先顯示哪個。"""
    d = request.json
    idx = int(d['idx'])
    t0 = time.time()
    try:
        answer = _run_model(idx, d['question'], d.get('context') or None)
    except Exception as e:
        answer = f"[模型執行錯誤：{e}]"
    sec = round(time.time() - t0, 1)
    print(f"🤖 模型 {idx} 完成 {sec}s")
    return jsonify({'answer': answer, 'seconds': sec})


@app.route('/ask', methods=['POST'])
def ask():
    """舊介面（一次回傳六個結果），保留給其他程式呼叫。"""
    question = request.json['question']
    evidence = R.retrieve(question)['evidence']
    results = [None] * len(APP_SLOTS)
    with ThreadPoolExecutor(max_workers=len(APP_SLOTS)) as executor:
        futs = {executor.submit(_run_model, i, question, evidence): i for i in range(len(APP_SLOTS))}
        for future in as_completed(futs):
            i = futs[future]
            try:
                answer = future.result()
            except Exception as e:
                answer = f"[模型執行錯誤：{e}]"
            results[i] = {'answer': answer, 'sources': _sources(evidence) if APP_SLOTS[i][1] else None}
    return jsonify({'results': results})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000, debug=False)

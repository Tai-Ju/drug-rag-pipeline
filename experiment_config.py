# -*- coding: utf-8 -*-
"""
正式實驗的固定參數（對應論文第三章）。
版本凍結後不要再改這個檔；每次執行都會把這個檔的內容抄進 runs/<tag>/manifest.json。
"""
import os

# ── 知識庫與檢索（3.3.7–3.3.10）────────────────────────────────────────────
CHROMA_PATH   = os.getenv("DRUGRAG_CHROMA", "./chroma_db")
COLLECTION    = "drugs"
EMBED_MODEL   = "BAAI/bge-m3"          # 3.3.7
N_CANDIDATES  = 24                     # 3.3.9：向量與關鍵字各取前 24 名
TOP_K         = 8                      # 3.3.9：融合後取前 8 名
RRF_K         = 60                     # 式 (3-3)，Cormack et al. (2009)
BM25_K1       = 1.5                    # 式 (3-2)
BM25_B        = 0.75
QUERY_MODEL   = "qwen3:8b"             # 3.4.3：查詢處理固定用同一個本地模型
MAX_EN_KEYWORDS = 6                    # 3.3.10：不超過六個英文醫學關鍵詞
EN_RATIO      = 0.7                    # 3.4.3：英文字母比例超過 70% 視為英文問題
# 3.3.10：正向／反向查詢附加的檢索詞（以固定模板產生，不經模型，確保可重現）
POS_TERMS = "適應症 劑量 用法 indications dosage administration"
NEG_TERMS = "禁忌 警語 交互作用 contraindications warnings drug interactions"
# 重排序不在論文第三章的設計內，預設關閉；要做消融比較時設 RAG_RERANK=1
USE_RERANKER  = os.getenv("RAG_RERANK", "0") == "1"
RERANK_MODEL  = "BAAI/bge-reranker-v2-m3"

# ── 生成參數（3.4.6）：所有模型相同 ──────────────────────────────────────────
TEMPERATURE = 0
SEED        = 42
MAX_TOKENS  = 1500      # 最大輸出長度
NUM_CTX     = 16384     # 上下文長度（Ollama 預設值太小，會把檢索證據截掉）
WORD_LIMIT  = 800       # 3.5.5：提示詞中的字數上限
REPEATS     = 3         # 3.6.8：每案例生成三次，第一次送評，三次取中位數算效能
THINK       = False     # 關閉思考模式（Qwen3 等），讓輸出長度額度都用在答案上；預試後定案，勿再更改

# ── 受測模型（3.5.2，表 3-8；依 1151005、1151019 討論定案，115/11/02 更新）────────────
# 4 個本地模型 × 有／無 RAG ＝ 8 組（表 3-9，A–H）。全部 8 組都送藥師評分。
# backend：ollama 或 transformers；type：general（通用型）或 medical（醫療專用型）；base：底座模型
LOCAL_MODELS = [
    {"id": "qwen3",    "name": "Qwen3 (8B)",          "backend": "ollama",       "model": "qwen3:8b",
     "type": "general", "params_b": 8,  "base": "Qwen3",     "groups": ("A", "B")},
    {"id": "gemma3",   "name": "Gemma 3 (27B)",       "backend": "ollama",       "model": "gemma3:27b",
     "type": "general", "params_b": 27, "base": "Gemma 3",   "groups": ("C", "D")},
    # 1151214：MedGemma 改走 Ollama（原為 Transformers 載入 google/medgemma-27b-text-it，HF 權限未開通）。
    # 來源 hf.co/unsloth/medgemma-27b-text-it-GGUF:Q4_K_M（text-only 27B，Q4_K_M 與其他模型同一量化），匯入名稱 medgemma:27b-text
    {"id": "medgemma", "name": "MedGemma (27B)",      "backend": "ollama",       "model": "medgemma:27b-text",
     "type": "medical", "params_b": 27, "base": "Gemma 3",   "groups": ("E", "F")},
    # Baichuan-M2：中文醫療模型（底座 Qwen2.5-32B）。Ollama 官方庫沒有時，下載 GGUF 後用 Modelfile 匯入，
    # 匯入名稱請與下面的 model 一致（例：ollama create baichuan-m2:32b -f Modelfile）。【待確認：實際標籤】
    # 此模型為推理模型，輸出可能含 <think> 段落；rag_core 會把 <think>…</think> 移除後再送評。
    {"id": "baichuan", "name": "Baichuan-M2 (32B)",   "backend": "ollama",       "model": "baichuan-m2:32b",
     "type": "medical", "params_b": 32, "base": "Qwen2.5",   "groups": ("G", "H")},
]
# 預試（1151004）用過、正式實驗排除的模型，留作紀錄：
#   LLaMA 3 8B（無 RAG 時以英文作答）、Meditron 7B（上下文 2,048 放不下證據）、MedGemma 4B（中文差、規模小）

# ── 正式案例（3.5.4，表 3-10）：選藥→劑量→安全各一案；其餘 9 案作預試與藥師校準 ─────────
FORMAL_CASE_IDS = ["F07", "F02", "F05"]
# 擴充設計（3.4.10 查詢分流 × RAG）用全部 12 案：run_experiment.py retrieve --case-ids all

# ── 裁判模型（3.6.6；1151214 依論文 v6 定案：單一雲端裁判）────────────────────────
# 規則：裁判不得與受測模型同供應商或同系列。受測模型來自阿里巴巴（Qwen）、Google（Gemma、MedGemma）、
#       百川（Baichuan-M2，底座 Qwen2.5）；參考答案由 Claude 起草，所以也不能用 Anthropic（自我偏好偏誤）。
# 1151102 老師建議雲端裁判只用一個商用模型 → OpenAI GPT 系列；1151214 確認。原 Llama 主裁判取消，
# Llama 改為分層評估流程的本地評審模型（見下方 REVIEWER_MODELS，待預試後填入）。
# RQ4（v6）：本地優先的分層評估流程與藥師判定的一致性；單一 GPT 裁判即比較條件 E1，
#            並在 E4 中擔任「評審分歧時」的仲裁（只限模擬案例，不含病人資料）。
# 環境變數：export OPENAI_API_KEY=<金鑰>（OPENAI_BASE_URL 不設即為官方 API）
# model 填 GPT 的版本名稱，實驗當下用最新版並記錄。【待填：GPT 版本】
JUDGE_MODELS = [
    {"id": "gpt", "provider": "openai", "model": "", "api_key_env": "OPENAI_API_KEY", "base_url_env": "OPENAI_BASE_URL"},
]
# 分層評估流程（3.6.9）的本地評審模型：2–3 個，須與受測模型不同家族、且非中國大陸模型（如 Meta Llama 系列）。
# 皆以本機 Ollama 執行（OpenAI 相容格式：base_url http://localhost:11434/v1）。程式尚未實作，預試後填入。【待填】
REVIEWER_MODELS = []
JUDGE_MODEL = JUDGE_MODELS[0]          # 主裁判（相容舊程式）
JUDGE_REPEATS = 3       # 3.6.6：每份文件評三次取中位數
AR_QUESTIONS  = 3       # 式 (3-8) 的 N：由回答反推的問題數
CLOUD_MODEL = {"provider": "", "model": ""}     # 已取消雲端受測條件（1151005），保留空值以相容舊紀錄

# ── 可用門檻（1.6.11、3.8.5）：實驗前凍結 ────────────────────────────────────
THRESHOLD_D1      = 4   # 單一藥師：D1 ≥ 4 且重大錯誤數 = 0 為通過
THRESHOLD_RATERS  = 2   # 三位藥師中 ≥ 2 位通過，該文件達到可用門檻

# ── 盲測（3.6.1、3.9.5）──────────────────────────────────────────────────────
N_RATERS   = 3
BLIND_SEED = 20261004   # 隨機排序用的種子，固定後可重現同一份代碼表

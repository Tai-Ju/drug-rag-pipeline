# 💊 地端用藥建議系統｜Local LLM + RAG for Pharmacy Consultation

在本機執行的藥事諮詢輔助系統：以公開藥品資料建立知識庫，結合混合式檢索與多個本地大型語言模型，產出附來源的 SOAP 格式藥事諮詢草稿。**查詢、檢索與生成全程不經過雲端。**

🌐 **專案介紹**：[tai-ju.github.io/drug-rag-pipeline](https://tai-ju.github.io/drug-rag-pipeline/)　⚡ **互動 Demo**：[demo.html](https://tai-ju.github.io/drug-rag-pipeline/demo.html)

> 碩士論文的系統實作（國立臺北護理健康大學 資訊管理研究所，進行中）。評估結果將於論文口試後補上。
> ⚠️ 僅供學術研究，輸出為供藥師複核的草稿，不可作為臨床決策依據。

![screenshot](screenshot.png)

## 系統流程

```
用藥問題
  ↓  查詢處理：語言判別、關鍵詞擷取
  ↓  混合式檢索：向量（BGE-M3）＋ 關鍵字（BM25）→ RRF 融合
  ↓  提示詞：案例 ＋ 檢索證據 ＋ 輸出格式規範
  ↓  多個本地模型生成（並附無 RAG 對照組）
SOAP 格式諮詢草稿 ＋ 來源標示 ＋ 效能紀錄
```

## 重點

- **全程地端**：Ollama 執行 4 個本地模型（通用型與醫療專用型），統一 Q4_K_M 量化，可在單機 GPU 上運行。
- **混合式檢索**：語意向量與關鍵字檢索互補，中文斷詞處理中英混合查詢。
- **知識庫約 17 萬個片段**，全部為公開資料：openFDA、臺灣 TFDA 仿單與許可證、健保用藥品項、PubMed、RxNorm、WHO 基本藥物清單、公開臨床指引。授權條款禁止用於 AI 系統的資料不納入。
- **可比較、可追溯**：多模型並排、有無 RAG 對照，每次回答標示引用來源並記錄延遲與 token 數。
- **實驗流程化**：設定集中於 `experiment_config.py`，`run_experiment.py` 以版本凍結確保結果可重現。

## 技術

`Python` `Ollama` `ChromaDB` `BGE-M3` `BM25 / jieba` `Flask` `openFDA API` `PubMed E-utilities`

## 主要檔案

| 檔案 | 用途 |
|---|---|
| `rag_core.py` | 查詢處理、混合式檢索、提示詞組裝、生成與效能量測 |
| `app.py` | 網頁介面（多模型並排比較） |
| `run_experiment.py`、`experiment_config.py` | 實驗流程與參數 |
| `fetch_*.py`、`add_*.py`、`build_db_final.py` | 各資料來源下載與知識庫建置 |

資料庫與原始資料不在 repo 內，需以 `fetch_*.py` 下載後自行建置。

## 執行

```bash
pip install flask chromadb sentence-transformers ollama jieba requests
ollama pull qwen3:8b && ollama pull gemma3:27b
python app.py   # 開啟 http://127.0.0.1:8000
```

macOS 也可在 Finder 雙擊 `啟動系統_含Baichuan.command`，會自動檢查 Ollama、下載缺少的模型並啟動。

## 版本

- **v2（目前）**：混合式檢索、知識庫擴充至臺灣資料、4 個本地模型、SOAP 格式輸出、實驗流程
- **v1**（[tag `v1-2026-05`](https://github.com/Tai-Ju/drug-rag-pipeline/tree/v1-2026-05)）：單純向量檢索、3 個通用模型的初版雛形

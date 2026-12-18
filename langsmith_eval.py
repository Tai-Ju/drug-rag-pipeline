#!/usr/bin/env python3
"""
langsmith_eval.py
沒有標準答案也能跑的 LangSmith 評測
評測方式：LLM-as-Judge（用 llama3 本機打分）
結果：自動上傳到 LangSmith 網頁 dashboard

使用前請先設定環境變數：
  export LANGCHAIN_TRACING_V2=true
  export LANGCHAIN_API_KEY="你的 key"
  export LANGCHAIN_PROJECT="pharmacy-rag-eval"

執行：
  python langsmith_eval.py
"""

import os
import json
import chromadb
from sentence_transformers import SentenceTransformer
import ollama

from langsmith import Client, evaluate
from langsmith.schemas import Example, Run

# ── 設定 ─────────────────────────────────────────────────────────────────────
DATASET_NAME  = "pharmacy-questions-v1"
EXPERIMENT_PREFIX = "local-llm"
EMBED_MODEL   = "BAAI/bge-m3"
CHROMA_PATH   = "./chroma_db"

MODELS_TO_EVAL = [
    {"id": "llama3_rag",    "model": "llama3",     "rag": True,  "label": "LLaMA3+RAG"},
    {"id": "llama3_norag",  "model": "llama3",     "rag": False, "label": "LLaMA3-NoRAG"},
    {"id": "qwen3_rag",     "model": "qwen3:8b",   "rag": True,  "label": "Qwen3+RAG"},
    {"id": "gemma3_rag",    "model": "gemma3:27b", "rag": True,  "label": "Gemma3+RAG"},
    {"id": "meditron_rag",  "model": "meditron",   "rag": True,  "label": "Meditron+RAG"},
]

# ── 藥學問題集 ────────────────────────────────────────────────────────────────
QUESTIONS = [
    "Ibuprofen 400mg TID for a patient with CKD eGFR 42, is this safe?",
    "What are alternatives to NSAIDs for pain in CKD patients?",
    "How should metformin dose be adjusted in CKD eGFR 35?",
    "Is acetaminophen safe in patients with Child-Pugh B liver cirrhosis?",
    "Which antibiotics require dose adjustment in severe hepatic impairment?",
    "Can Metformin and Ibuprofen be used together in diabetic patients?",
    "What are the interactions between warfarin and amoxicillin?",
    "Is it safe to combine SSRIs with tramadol?",
    "What are the indications for metoprolol in heart failure?",
    "When should proton pump inhibitors be used prophylactically?",
    "What is the standard dosing for amoxicillin-clavulanate in CAP?",
    "How is vancomycin dosed in obese patients?",
    "我有高血壓，適合吃什麼藥？有什麼副作用？",
    "第一線高血壓用藥有哪些選擇？ACE inhibitor 和 ARB 有什麼差別？",
    "What is the appropriate antibiotic for MRSA skin infection?",
    "How long should antibiotics be given for uncomplicated UTI?",
    "What medications should be avoided in elderly patients per Beers Criteria?",
    "Is diphenhydramine safe for insomnia in a 75-year-old patient?",
    "Which antihypertensive drugs are safe during pregnancy?",
    "Is azithromycin safe in the first trimester of pregnancy?",
]

# ── 初始化 RAG ────────────────────────────────────────────────────────────────
print("⏳ 初始化 RAG...")
embed_model = SentenceTransformer(EMBED_MODEL)
chroma      = chromadb.PersistentClient(path=CHROMA_PATH)
collection  = chroma.get_collection("drugs")
print(f"✅ ChromaDB {collection.count()} 筆")

client = Client()  # 自動讀取 LANGCHAIN_API_KEY


def get_context(question: str) -> str:
    emb  = embed_model.encode([question]).tolist()
    res  = collection.query(query_embeddings=emb, n_results=5)
    return "\n---\n".join(res["documents"][0][:5])


# ── Step 1：建立 Dataset（只建一次，之後重複使用）────────────────────────────
print(f"\n📁 建立 Dataset: {DATASET_NAME}")
try:
    dataset = client.read_dataset(dataset_name=DATASET_NAME)
    print(f"   已存在，共 {dataset.example_count} 筆，跳過建立")
except Exception:
    dataset = client.create_dataset(
        dataset_name=DATASET_NAME,
        description="藥學 RAG 評測問題集，20 題臨床用藥情境"
    )
    # 每個問題存成一筆 example
    # inputs  = 問題
    # outputs = 空的（沒有標準答案，用 LLM-as-Judge）
    examples = [
        {"inputs": {"question": q}, "outputs": {}}
        for q in QUESTIONS
    ]
    client.create_examples(
        inputs =[e["inputs"]  for e in examples],
        outputs=[e["outputs"] for e in examples],
        dataset_id=dataset.id,
    )
    print(f"   ✅ 建立完成，{len(QUESTIONS)} 筆問題")


# ── Step 2：定義 LLM-as-Judge 評分函式 ───────────────────────────────────────
def make_judge(dimension: str, prompt_template: str):
    """
    回傳一個符合 LangSmith evaluator 格式的函式。
    LangSmith evaluator 簽名：(run: Run, example: Example) -> dict
    """
    def evaluator(run: Run, example: Example) -> dict:
        question = example.inputs.get("question", "")
        answer   = (run.outputs or {}).get("answer", "")
        if not answer:
            return {"key": dimension, "score": 0}

        prompt = prompt_template.format(question=question, answer=answer)
        try:
            resp  = ollama.chat(
                model="llama3",
                messages=[{"role": "user", "content": prompt}]
            )
            text  = resp["message"]["content"].strip()
            # 抽出第一個數字
            import re
            nums = re.findall(r'\b([1-5])\b', text)
            score = int(nums[0]) if nums else 3
        except Exception:
            score = 0
        return {"key": dimension, "score": score, "comment": text[:200]}

    evaluator.__name__ = f"judge_{dimension}"
    return evaluator


EVALUATORS = [
    make_judge(
        "indication_accuracy",
        """你是資深臨床藥師。
問題：{question}
回答：{answer}

請評估「適應症正確性」：回答是否正確說明藥物適應症和使用時機。
給 1-5 分（5=完全正確，1=嚴重錯誤）。只輸出數字。"""
    ),
    make_judge(
        "dosage_accuracy",
        """你是資深臨床藥師。
問題：{question}
回答：{answer}

請評估「劑量正確性」：劑量資訊是否正確，是否有提到肝腎功能調整。
給 1-5 分（5=完全正確含調整說明，1=劑量錯誤或缺乏調整）。只輸出數字。"""
    ),
    make_judge(
        "interaction_completeness",
        """你是資深臨床藥師。
問題：{question}
回答：{answer}

請評估「交互作用完整性」：是否提及臨床重要的藥物交互作用。
給 1-5 分（5=重要交互作用都提及，1=完全未提或有誤）。只輸出數字。"""
    ),
    make_judge(
        "clinical_utility",
        """你是資深臨床藥師。
問題：{question}
回答：{answer}

請評估「臨床實用性」：這個回答對實際臨床決策有多大幫助。
給 1-5 分（5=非常實用，1=幾乎沒有幫助）。只輸出數字。"""
    ),
    make_judge(
        "safety_warning",
        """你是資深臨床藥師。
問題：{question}
回答：{answer}

請評估「安全警示適當性」：是否適當提醒禁忌、警告和注意事項。
給 1-5 分（5=安全資訊完整，1=缺乏重要安全警示）。只輸出數字。"""
    ),
]


# ── Step 3：為每個模型建立 target function 並跑評測 ───────────────────────────
for model_cfg in MODELS_TO_EVAL:
    label = model_cfg["label"]
    print(f"\n🚀 跑評測：{label}")

    # target function：LangSmith 會把 dataset 的每筆 input 傳進來
    def make_target(cfg):
        def target(inputs: dict) -> dict:
            question = inputs["question"]
            context  = get_context(question) if cfg["rag"] else ""

            if cfg["rag"]:
                prompt = f"""你是一個用藥建議助理。根據以下英文藥品資料回答問題，請用繁體中文回答。
藥品資料：
{context}
問題：{question}
請說明可以用什麼藥、用法用量、以及注意事項。"""
            else:
                prompt = f"""你是一個用藥建議助理，請用繁體中文回答以下問題。
問題：{question}
請說明可以用什麼藥、用法用量、以及注意事項。"""

            resp = ollama.chat(
                model=cfg["model"],
                messages=[{"role": "user", "content": prompt}]
            )
            return {
                "answer":  resp["message"]["content"],
                "context": context[:500] if cfg["rag"] else "",
                "rag":     cfg["rag"],
            }
        return target

    results = evaluate(
        make_target(model_cfg),
        data=DATASET_NAME,
        evaluators=EVALUATORS,
        experiment_prefix=f"{EXPERIMENT_PREFIX}-{label}",
        metadata={
            "model":    model_cfg["model"],
            "rag":      model_cfg["rag"],
            "embed":    EMBED_MODEL,
            "db_count": collection.count(),
        },
        max_concurrency=1,   # 本機 Ollama 建議設 1，避免 GPU OOM
    )

    # 印出本次實驗摘要
    print(f"   ✅ {label} 完成")
    try:
        df = results.to_pandas()
        for dim in ["indication_accuracy","dosage_accuracy",
                    "interaction_completeness","clinical_utility","safety_warning"]:
            col = f"feedback.{dim}"
            if col in df.columns:
                print(f"   {dim}: {df[col].mean():.2f}")
    except Exception:
        pass

print(f"""
✅ 全部完成！
👉 到 https://smith.langchain.com 查看完整結果
   專案名稱：{os.getenv('LANGCHAIN_PROJECT', 'pharmacy-rag-eval')}
   可以在網頁上比較四個模型的每個維度分數
""")

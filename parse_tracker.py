#!/usr/bin/env python3
"""解析 pharmacy_guideline_tracker_full.html 的 156 條 guideline，
精確比對本地 11 個 PDF，輸出可補庫清單與缺 PDF 清單。"""
import re, json, os, chromadb
from collections import Counter

BASE = os.path.dirname(os.path.abspath(__file__))
HTML = os.path.join(BASE, "rag", "pharmacy_guideline_tracker_full.html")
RAG_PDF = os.path.join(BASE, "rag")

# 1) 解析 DATA 陣列
t = open(HTML, encoding="utf-8", errors="ignore").read()
s = re.findall(r"<script[^>]*>(.*?)</script>", t, re.DOTALL)[0]
m = re.search(r"const\s+DATA\s*=\s*\[(.*?)\];", s, re.DOTALL)
block = m.group(1)
items = []
for om in re.finditer(r"\{(.*?)\}", block):
    d = {kv.group(1): kv.group(2) for kv in re.finditer(r'(\w+):\s*"([^"]*)"', om.group(1))}
    if d:
        items.append(d)
print(f"✅ 解析到 {len(items)} 條 guideline")

# 2) 本地 PDF → guideline id 精確對照
local_pdfs = [f for f in os.listdir(RAG_PDF) if f.lower().endswith(".pdf")]
PDF_TO_GUIDE = {
    "2024 ESC Guidelines for the management of elevated blood pressure and hypertension.pdf": "ESC-HTN-2024",
    "2021 ESC Guidelines for the diagnosis and treatment of acute and chronic heart failure.pdf": "ESC-HF-2021",
    "2024 ESC Guidelines for the management of chronic coronary syndromes.pdf": "ESC-CCS-2024",
    "2023 ESC Guidelines for the management of acute coronary syndromes.pdf": "ESC-ACS-NSTEMI-2023",
    "ESC AFib 2024 ESC Guidelines Atrial Fibrillation.pdf": "ESC-AFib-2024",
    "ESC Dyslipidemia 2025 ESC Focused Update Treatment of Dyslipidaemias.pdf": "ESC-Dyslipidemia-2025",
    "ESC Valvular Heart Disease 2025 ESCEACTS Guidelines Valvular Heart Disease.pdf": "ESC-VHD-2025",
    "ACC AHA ACS 2023 AHA ACC Guideline Acute Coronary Syndromes.pdf": "ACC-ACS-2023",
    "ACC AHA AFib 2023 AHA ACC ACC PHRS Guideline Diagnosis & Management of AFib.pdf": "ACC-Afib-2023",
    "ACC AHA Heart Failure 2022 AHA ACC HFSA Guideline Management of Heart Failure.pdf": "ACC-HF-2022",
    "ACC AHA Hypertension 2017 ACC AHA Guideline High Blood Pressure in Adults.pdf": "ACC-HTN-2017",
}
id_to_item = {it["id"]: it for it in items}
guide_to_pdf = {gid: pf for pf, gid in PDF_TO_GUIDE.items() if gid in id_to_item}
print(f"📁 本地 PDF：{len(local_pdfs)} 個，對應到 {len(guide_to_pdf)} 條 guideline")

# 3) 比對現有 ChromaDB（分批取）
client = chromadb.PersistentClient(path=os.path.join(BASE, "chroma_db"))
col = client.get_collection("drugs")
total = col.count()
parts = []
for off in range(0, total, 5000):
    part = col.get(include=["metadatas"], limit=5000, offset=off)["metadatas"]
    parts.append(" ".join((m.get("source","")+" "+m.get("drug_name","")+" "+(m.get("title","") or "")) for m in part).lower())
all_text = " ".join(parts)
print(f"🗄️  ChromaDB 現有 {total} 筆")

def covered(it):
    keys = [it.get("id",""), it.get("name",""), it.get("full","")]
    return any(k and k.lower() in all_text for k in keys)

# 4) 分類
have_pdf, missing = [], []
for it in items:
    pdf = guide_to_pdf.get(it["id"])
    rec = {**it, "local_pdf": pdf, "in_db": covered(it)}
    (have_pdf if pdf else missing).append(rec)

out = {"total": len(items), "have_pdf": have_pdf, "missing": missing}
json.dump(out, open(os.path.join(RAG_PDF, "tracker_analysis.json"), "w"), ensure_ascii=False, indent=2)

print(f"\n=== 總結 ===")
print(f"  總指引：{len(items)}")
print(f"  本地有 PDF 可補庫：{len(have_pdf)}")
print(f"  缺 PDF：{len(missing)}")
print(f"  本庫已涵蓋（id/name 命中）：{sum(1 for r in have_pdf+missing if r['in_db'])}")

print(f"\n=== 可立即補庫（{len(have_pdf)}）===")
for r in have_pdf:
    print(f"  [{r['cat']}] {r['name']} ({r['ver']}) <- {r['local_pdf']}")

print(f"\n=== 缺 PDF 依科別統計 ===")
for c, n in Counter(r["cat"] for r in missing).items():
    print(f"  {c}: {n}")

free_missing = [r for r in missing if r.get("acc") == "free"]
print(f"\n=== 缺 PDF 但標記 free（可優先抓官方開放版，共 {len(free_missing)}）===")
for r in free_missing[:50]:
    print(f"  [{r['cat']}] {r['name']} ({r['ver']}) {r['url']}")

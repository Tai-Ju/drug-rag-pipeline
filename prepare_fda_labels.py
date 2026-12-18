#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FDA 藥品標籤重建・第一步：清理、合併、切分（論文 3.3.3–3.3.6）。
讀 fda_all.json 等原始檔，輸出 rag/fda_labels/chunks.jsonl 與 build_log.json。
這一步不需要嵌入模型；第二步 rebuild_fda_labels.py 才寫入資料庫。

與系統原型的差異（3.3.5）：
  - 原型每個欄位只取前 500 字元；這裡保留欄位全文，再以 900 字元、重疊 120 字元切分。
  - 原型只取成藥標籤的欄位名稱（do_not_use 等），處方藥的禁忌、警語多數沒被收進來；
    這裡同時對應處方藥與成藥兩種標籤格式的欄位。
  - 每個片段保留藥品名稱與欄位名稱，並附上 3.3.6 的中繼資料。
"""
import json, os, re, sys, time, hashlib
from collections import Counter, defaultdict

RAW_FILES   = ["fda_all.json", "drug_labels.json", "drug_labels2.json"]
OUT_DIR     = "rag/fda_labels"
CHUNK_SIZE  = 900     # 3.3.5
OVERLAP     = 120
MIN_CHARS   = 40      # 短於此長度的欄位視為無內容

# 欄位對應：論文的五類內容（成分、適應症、劑量用法、警語、禁用情形），
# 另加交互作用與特殊族群（處方藥新格式中這兩項獨立成章，不含在警語內）。
FIELDS = [
    ("active_ingredient",            "Active Ingredient",               "成分"),
    ("boxed_warning",                "Boxed Warning",                   "警語"),
    ("indications_and_usage",        "Indications and Usage",           "適應症"),
    ("purpose",                      "Purpose",                         "適應症"),
    ("dosage_and_administration",    "Dosage and Administration",       "劑量用法"),
    ("contraindications",            "Contraindications",               "禁用情形"),
    ("do_not_use",                   "Do Not Use",                      "禁用情形"),
    ("warnings_and_cautions",        "Warnings and Precautions",        "警語"),
    ("warnings",                     "Warnings",                        "警語"),
    ("precautions",                  "Precautions",                     "警語"),
    ("ask_doctor",                   "Ask a Doctor Before Use",         "警語"),
    ("ask_doctor_or_pharmacist",     "Ask a Doctor or Pharmacist",      "警語"),
    ("stop_use",                     "Stop Use and Ask a Doctor",       "警語"),
    ("when_using",                   "When Using This Product",         "警語"),
    ("drug_interactions",            "Drug Interactions",               "交互作用"),
    ("use_in_specific_populations",  "Use in Specific Populations",     "特殊族群"),
]
# 舊格式標籤的交互作用、懷孕等小節已包含在 precautions 全文內，避免重複收錄
SKIP_IF_PRESENT = {"drug_interactions": "precautions"}
KEEP_TYPES = {"HUMAN PRESCRIPTION DRUG", "HUMAN OTC DRUG"}


def iter_records(path):
    try:
        import ijson
        with open(path, "rb") as f:
            yield from ijson.items(f, "results.item")
    except ImportError:
        with open(path, encoding="utf-8") as f:
            yield from json.load(f)["results"]


def clean(text):
    text = text.replace(" ", " ").replace("�", "")
    return re.sub(r"\s+", " ", text).strip()


def split_chunks(text, size=CHUNK_SIZE, overlap=OVERLAP):
    """固定長度加重疊；切點往前找最近的空白，避免把一個字切成兩半。"""
    if len(text) <= size:
        return [text]
    out, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            sp = text.rfind(" ", end - 80, end)
            if sp > start:
                end = sp
        out.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in out if c]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    log = {"built_at": time.strftime("%Y-%m-%d %H:%M:%S"), "raw_files": {}, "params":
           {"chunk_size": CHUNK_SIZE, "overlap": OVERLAP, "fields": [f[0] for f in FIELDS]}}
    seen_ids, stats = set(), Counter()
    groups = defaultdict(list)        # 合併鍵 → 候選標籤
    for path in RAW_FILES:
        if not os.path.exists(path):
            log["raw_files"][path] = "找不到，略過"; continue
        n = 0
        for d in iter_records(path):
            n += 1; stats["原始筆數"] += 1
            sid = d.get("set_id") or d.get("id")
            if not sid or sid in seen_ids:
                stats["排除：重複的標籤識別碼"] += 1; continue
            seen_ids.add(sid)
            o = d.get("openfda") or {}
            ptype = (o.get("product_type") or [""])[0]
            if ptype not in KEEP_TYPES:
                stats["排除：無 openFDA 產品資訊，無法辨識藥品與回溯來源"] += 1; continue
            generic = clean(", ".join(o.get("generic_name") or o.get("substance_name") or [])).lower()
            brand = clean((o.get("brand_name") or [""])[0])
            if not generic:
                stats["排除：無學名"] += 1; continue
            secs = {}
            for key, label, cat in FIELDS:
                if key not in d: continue
                dep = SKIP_IF_PRESENT.get(key)
                if dep and dep in d: continue
                txt = clean(" ".join(d[key]))
                if len(txt) >= MIN_CHARS:
                    secs[key] = txt
            if not secs:
                stats["排除：所選欄位皆無內容"] += 1; continue
            route = clean(", ".join(sorted(o.get("route") or []))).lower()
            groups[(ptype, generic, route)].append({
                "set_id": sid, "brand": brand, "generic": generic, "route": route, "ptype": ptype,
                "effective_time": d.get("effective_time", ""), "secs": secs,
                "total": sum(len(v) for v in secs.values())})
        log["raw_files"][path] = {"records": n, "mtime": time.strftime("%Y-%m-%d", time.localtime(os.path.getmtime(path)))}

    # 3.3.3：同學名、同給藥途徑、同產品類別的標籤合併為一筆，保留版本日期最新者（同日取內容較完整者）
    chunks, per_field, per_type = [], Counter(), Counter()
    retrieved = max((v["mtime"] for v in log["raw_files"].values() if isinstance(v, dict)), default="")
    with open(os.path.join(OUT_DIR, "chunks.jsonl"), "w", encoding="utf-8") as out:
        for key, cands in sorted(groups.items()):
            best = max(cands, key=lambda c: (c["effective_time"], c["total"]))
            stats["納入標籤數（合併後）"] += 1
            stats["合併掉的同學名標籤數"] += len(cands) - 1
            per_type[best["ptype"]] += 1
            name = best["brand"] or best["generic"]
            title = name if name.lower() == best["generic"] else f"{name} ({best['generic']})"
            for fkey, label, cat in FIELDS:
                if fkey not in best["secs"]: continue
                parts = split_chunks(best["secs"][fkey])
                for i, body in enumerate(parts):
                    text = f"Drug: {title} | Section: {label}\n{body}"
                    rec = {"id": f"fda::{best['set_id']}::{fkey}::{i}", "text": text, "meta": {
                        "source": "FDA Label", "drug_name": name[:80], "generic_name": best["generic"][:200],
                        "field": fkey, "category": cat, "language": "en",
                        "product_type": best["ptype"], "route": best["route"][:80],
                        "version": best["effective_time"], "retrieved": retrieved,
                        "license": "第一級：美國政府公開資料（openFDA，CC0）",
                        "url": f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={best['set_id']}",
                        "merged_labels": len(cands), "chunk_index": i, "chunk_total": len(parts)}}
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    per_field[fkey] += 1
                    stats["片段數"] += 1
    log.update(stats=dict(stats), labels_by_type=dict(per_type), chunks_by_field=dict(per_field.most_common()))
    with open(os.path.join(OUT_DIR, "build_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)
    for k, v in stats.items(): print(f"  {k}：{v}")
    print("  各產品類別標籤數：", dict(per_type))
    print("  各欄位片段數：", dict(per_field.most_common()))
    print(f"✅ 已輸出 {OUT_DIR}/chunks.jsonl 與 build_log.json")


if __name__ == "__main__":
    main()

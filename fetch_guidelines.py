#!/usr/bin/env python3
"""依 pharmacy_guideline_tracker_full.html 的 156 條清單，抓取 acc=free 且
「明確允許 AI/教育用途或開放授權」的來源正文，轉文字存入 rag/guideline_texts/。
- 白名單來源：WHO, CDC, NICE, CPIC, GOLD, GINA, ILCOR, WSES 等公共/開放機構
- 跳過 ESC/ACC/AHA/NCCN/KDIGO/各醫學會（有 AI 訓練限制聲明）
- 每條存 {id}.md，並產 guidelines_fetch_report.json
"""
import json, os, re, time
from collections import Counter

BASE = os.path.dirname(os.path.abspath(__file__))
RAG = os.path.join(BASE, "rag")
OUT = os.path.join(RAG, "guideline_texts")
os.makedirs(OUT, exist_ok=True)
d = json.load(open(os.path.join(RAG, "tracker_analysis.json")))
rows = d["have_pdf"] + d["missing"]
free = [r for r in rows if r.get("acc") == "free"]

# 開放/教育友好白名單（域名關鍵字）
WHITELIST = ["who.int", "who.", "cdc.gov", "nice.org", "cpicpgx.org",
             "goldcopd", "ginasthma", "ilcor.org", "wses.org.uk", "eso-stroke.org",
             "worldburn", "euroburn", "isth.org", "hcvguidelines.org"]

def is_open(r):
    u = r.get("url", "").lower()
    return any(w in u for w in WHITELIST)

open_rows = [r for r in free if is_open(r)]
skip_rows = [r for r in free if not is_open(r)]
print(f"free 總數 {len(free)} | 開放可抓 {len(open_rows)} | 跳過(需授權) {len(skip_rows)}")

# 若 web_extract 不可用，改 requests+trafilatura；這裡用簡易方式：
# 由於在終端環境，我們用 urllib + 簡單清洗；若失敗記錄
import urllib.request, ssl
ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

def fetch_text(url):
    # PDF 分支
    if url.lower().endswith(".pdf") or "goldcopd.org/wp-content" in url or "ginasthma" in url and "pdf" in url:
        try:
            import fitz
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            data = urllib.request.urlopen(req, timeout=60, context=ctx).read()
            doc = fitz.open(stream=data, filetype="pdf")
            return "\n".join(p.get_text() for p in doc)
        except Exception:
            pass
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research)"})
    html = urllib.request.urlopen(req, timeout=30, context=ctx).read().decode("utf-8", "ignore")
    # WHO item 頁找 PDF 連結
    if "who.int/publications" in url:
        pm = re.search(r'href="([^"]+\.pdf)"', html)
        if pm:
            return fetch_text("https://www.who.int" + pm.group(1) if pm.group(1).startswith("/") else pm.group(1))
    m = re.search(r"<(main|article)[^>]*>(.*?)</\1>", html, re.DOTALL | re.I)
    body = m.group(2) if m else re.sub(r"(?is)<(script|style).*?</\1>", "", html)
    txt = re.sub(r"(?is)<[^>]+>", " ", body)
    txt = re.sub(r"&[a-z]+;", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt

report = {"fetched": [], "failed": [], "skipped_need_license": []}
for r in open_rows:
    gid = r["id"]; url = r["url"]
    try:
        txt = fetch_text(url)
        if len(txt) < 400:
            # 可能是 landing page，試首頁再找連結（簡易：記錄）
            report["failed"].append({"id": gid, "name": r["name"], "url": url, "reason": f"正文過短 {len(txt)}"})
            continue
        fn = os.path.join(OUT, f"{gid}.md")
        with open(fn, "w") as f:
            f.write(f"# {r.get('full') or r['name']}\n\n")
            f.write(f"來源: {r['cat']} | {r['name']} ({r['ver']})\n")
            f.write(f"原URL: {url}\n\n---\n\n")
            f.write(txt)
        report["fetched"].append({"id": gid, "name": r["name"], "chars": len(txt), "file": fn})
        print(f"✅ {r['name']} ({len(txt)} 字)")
    except Exception as e:
        report["failed"].append({"id": gid, "name": r["name"], "url": url, "reason": str(e)[:120]})
        print(f"⚠️  {r['name']} 失敗: {e}")
    time.sleep(0.5)

# 跳過清單（待授權）
for r in skip_rows:
    report["skipped_need_license"].append({"id": r["id"], "name": r["name"],
        "org": r["url"].split("/")[2] if "//" in r["url"] else r["url"], "url": r["url"]})

json.dump(report, open(os.path.join(RAG, "guidelines_fetch_report.json"), "w"), ensure_ascii=False, indent=2)
print(f"\n=== 結果 ===")
print(f"已抓: {len(report['fetched'])} | 失敗: {len(report['failed'])} | 跳過需授權: {len(report['skipped_need_license'])}")
print(f"報告: rag/guidelines_fetch_report.json")

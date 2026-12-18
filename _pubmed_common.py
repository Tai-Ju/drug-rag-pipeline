"""共用函式：帶 api_key 的 PubMed esearch + esummary"""
import requests
import json
import time
import os

# 🔧 FIX: 從環境變數讀取，避免 key 硬編碼；若未設定則使用空字串（無 key 仍可用，只是 rate limit 較低）
PUBMED_API_KEY = os.getenv("PUBMED_API_KEY", "")
BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

def pubmed_search(query: str, retmax: int = 200) -> list[str]:
    """回傳 PMID 列表"""
    params = {
        "db": "pubmed",
        "term": query,
        "retmax": retmax,
        "retmode": "json",
    }
    if PUBMED_API_KEY:
        params["api_key"] = PUBMED_API_KEY  # 🔧 FIX: 帶 api_key → rate limit 10/s (vs 3/s)
    try:
        r = requests.get(f"{BASE}/esearch.fcgi", params=params, timeout=30)
        return r.json().get("esearchresult", {}).get("idlist", [])
    except Exception as e:
        print(f"  esearch 失敗: {e}")
        return []

def pubmed_summary(ids: list[str]) -> dict:
    """批次抓 esummary，回傳 {pmid: article_dict}"""
    if not ids:
        return {}
    params = {
        "db": "pubmed",
        "id": ",".join(ids),
        "retmode": "json",
    }
    if PUBMED_API_KEY:
        params["api_key"] = PUBMED_API_KEY
    try:
        r = requests.get(f"{BASE}/esummary.fcgi", params=params, timeout=60)
        return r.json().get("result", {})
    except Exception as e:
        print(f"  esummary 失敗: {e}")
        return {}

def parse_article(data: dict, pid: str, keyword: str) -> dict | None:
    if pid not in data:
        return None
    a = data[pid]
    title = a.get("title", "")
    if not title:
        return None
    return {
        "title":   title,
        "journal": a.get("source", ""),
        "date":    a.get("pubdate", ""),
        "authors": ", ".join([au.get("name", "") for au in a.get("authors", [])[:3]]),
        "keyword": keyword,
        "pmid":    pid,
    }

def merge_and_save(new_articles: list[dict], filepath: str = "pubmed.json"):
    """合併舊資料、去重、存檔"""
    try:
        with open(filepath) as f:
            old = json.load(f)["articles"]
    except FileNotFoundError:
        old = []

    all_articles = old + new_articles
    seen, unique = set(), []
    for a in all_articles:
        if a["pmid"] not in seen:
            seen.add(a["pmid"])
            unique.append(a)

    with open(filepath, "w") as f:
        json.dump({"articles": unique}, f)
    return unique

"""
fetch_pubmed.py — 第一批關鍵字
🔧 FIX: 使用 _pubmed_common 帶 api_key（rate limit 3→10 req/s）
"""
import time
from _pubmed_common import pubmed_search, pubmed_summary, parse_article, merge_and_save

KEYWORDS = [
    'headache treatment', 'pain relief medication', 'antibiotic treatment',
    'hypertension drug therapy', 'diabetes medication', 'antihistamine allergy',
    'gastric ulcer treatment', 'fever medication', 'anticoagulant therapy',
    'antidepressant medication',
]

all_articles = []
for kw in KEYWORDS:
    ids = pubmed_search(kw, retmax=50)
    if not ids:
        continue
    data = pubmed_summary(ids)
    for pid in ids:
        a = parse_article(data, pid, kw)
        if a:
            all_articles.append(a)
    print(f"{kw}: 累計 {len(all_articles)} 筆")
    time.sleep(0.3)

unique = merge_and_save(all_articles)
print(f"完成，共 {len(unique)} 筆")

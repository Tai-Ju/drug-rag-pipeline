"""
fetch_pubmed2.py — 第二批關鍵字
🔧 FIX: 使用 _pubmed_common 帶 api_key
"""
import time
from _pubmed_common import pubmed_search, pubmed_summary, parse_article, merge_and_save

KEYWORDS = [
    'antibiotic resistance treatment', 'cholesterol lowering medication',
    'asthma inhaler therapy', 'anxiety medication treatment',
    'insomnia sleep medication', 'anti-inflammatory drug therapy',
    'antifungal medication', 'antiviral medication treatment',
    'chemotherapy side effects', 'immunosuppressant drug therapy',
    'thyroid medication treatment', 'osteoporosis drug therapy',
    'migraine medication treatment', 'epilepsy anticonvulsant therapy',
    'kidney disease medication', 'liver disease drug therapy',
    'heart failure medication', 'stroke prevention medication',
    'rheumatoid arthritis treatment', 'COVID antiviral treatment',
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

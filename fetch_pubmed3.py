"""
fetch_pubmed3.py — 第三批關鍵字
🔧 FIX: 使用 _pubmed_common 帶 api_key
"""
import time
from _pubmed_common import pubmed_search, pubmed_summary, parse_article, merge_and_save

KEYWORDS = [
    'drug interaction clinical', 'pediatric medication dosage',
    'elderly drug therapy', 'pregnancy medication safety',
    'anticoagulant warfarin therapy', 'opioid pain management',
    'antihypertensive drug comparison', 'statin cardiovascular therapy',
    'proton pump inhibitor therapy', 'beta blocker heart therapy',
    'ACE inhibitor kidney protection', 'diuretic fluid therapy',
    'benzodiazepine anxiety treatment', 'SSRI depression treatment',
    'antipsychotic schizophrenia therapy', 'mood stabilizer bipolar',
    'corticosteroid inflammation therapy', 'insulin diabetes management',
    'bronchodilator COPD treatment', 'antiplatelet stroke prevention',
    'calcium channel blocker therapy', 'ARB hypertension treatment',
    'fibrate cholesterol therapy', 'H2 blocker acid therapy',
    'antiepileptic seizure treatment', 'NSAID inflammation pain',
    'muscle relaxant therapy', 'antiemetic nausea treatment',
    'laxative constipation therapy', 'antiparasitic infection treatment',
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

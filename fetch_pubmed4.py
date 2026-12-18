"""
fetch_pubmed4.py — 第四批大量關鍵字（retmax=200，分批 esummary）
🔧 FIX: 使用 _pubmed_common 帶 api_key
"""
import time
from _pubmed_common import pubmed_search, pubmed_summary, parse_article, merge_and_save

KEYWORDS = [
    'drug therapy clinical trial', 'medication adverse effects',
    'pharmacotherapy guidelines', 'drug dosage optimization',
    'antibiotic clinical outcome', 'cardiovascular drug therapy',
    'neurological medication treatment', 'psychiatric drug therapy',
    'oncology chemotherapy protocol', 'infectious disease antibiotic',
    'respiratory medication therapy', 'gastrointestinal drug treatment',
    'endocrine hormone therapy', 'autoimmune disease medication',
    'pain management opioid', 'analgesia clinical study',
    'antiviral hepatitis treatment', 'HIV antiretroviral therapy',
    'tuberculosis drug regimen', 'malaria antimalarial treatment',
    'vaccine immunization clinical', 'allergy immunotherapy drug',
    'dermatology topical medication', 'ophthalmology eye drops therapy',
    'nephrology renal drug therapy', 'hematology blood disorder medication',
    'orthopedic bone medication', 'dental antibiotic prophylaxis',
    'emergency medication protocol', 'ICU critical care drug',
    'pediatric antibiotic dosing', 'geriatric polypharmacy management',
    'drug pharmacokinetics study', 'bioavailability drug absorption',
    'drug metabolism liver enzyme', 'renal drug clearance',
    'drug protein binding', 'blood brain barrier drug',
    'drug resistance mechanism', 'drug synergy combination therapy',
]

all_articles = []
for kw in KEYWORDS:
    ids = pubmed_search(kw, retmax=200)
    if not ids:
        continue
    # 分批 100 筆一次 esummary
    for i in range(0, len(ids), 100):
        batch = ids[i:i+100]
        data  = pubmed_summary(batch)
        for pid in batch:
            a = parse_article(data, pid, kw)
            if a:
                all_articles.append(a)
        time.sleep(0.3)
    print(f"{kw}: 累計 {len(all_articles)} 筆")
    time.sleep(0.5)

unique = merge_and_save(all_articles)
print(f"完成，共 {len(unique)} 筆")

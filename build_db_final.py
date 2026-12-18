import json
import chromadb
from sentence_transformers import SentenceTransformer
from collections import Counter

docs = []
idx = 0

# ── 1. FDA 藥品仿單 ──────────────────────────────────────────────────────────
print("載入 FDA 仿單...")
for filename in ['drug_labels.json', 'drug_labels2.json', 'fda_all.json']:
    try:
        with open(filename) as f:
            data = json.load(f)
        for drug in data['results']:
            text = ''
            for field in ['active_ingredient', 'indications_and_usage',
                          'dosage_and_administration', 'warnings', 'do_not_use']:
                if field in drug:
                    text += f'{field}: {drug[field][0][:500]}\n'
            if text.strip():
                openfda = drug.get('openfda', {})
                name = (
                    openfda.get('brand_name') or
                    openfda.get('generic_name') or
                    openfda.get('substance_name') or
                    openfda.get('manufacturer_name') or
                    ['Unknown']
                )[0]
                docs.append({'id': str(idx), 'text': text, 'source': 'FDA Label', 'drug_name': name})
                idx += 1
        print(f"  ✓ {filename}: 累計 {idx} 筆")
    except FileNotFoundError:
        print(f"  ⚠ 找不到 {filename}，跳過")
    except (json.JSONDecodeError, KeyError) as e:
        print(f"  ⚠ {filename} 解析錯誤: {e}，跳過")

# ── 2. RxNorm ────────────────────────────────────────────────────────────────
print("載入 RxNorm...")
for filename in ['rxnorm.json', 'rxnorm_all.json']:
    try:
        with open(filename) as f:
            data = json.load(f)
        concepts = data.get('concepts', [])
        if not concepts:
            for group in data.get('drugGroup', {}).get('conceptGroup', []):
                concepts.extend(group.get('conceptProperties', []))
        for concept in concepts:
            text = f"drug_name: {concept['name']}\nrxcui: {concept['rxcui']}\n"
            docs.append({'id': str(idx), 'text': text, 'source': 'RxNorm',
                         'drug_name': concept['name'][:50]})
            idx += 1
        print(f"  ✓ {filename}: 累計 {idx} 筆")
    except FileNotFoundError:
        print(f"  ⚠ 找不到 {filename}，跳過")
    except (json.JSONDecodeError, KeyError) as e:
        print(f"  ⚠ {filename} 解析錯誤: {e}，跳過")

# ── 3. Adverse Events ────────────────────────────────────────────────────────
print("載入不良反應...")
for filename in ['adverse_events.json', 'adverse_events_all.json']:
    try:
        with open(filename) as f:
            data = json.load(f)
        for event in data['results']:
            patient   = event.get('patient', {})
            drugs     = patient.get('drug', [])
            reactions = patient.get('reaction', [])
            if not drugs or not reactions:
                continue
            drug_names     = ', '.join([d.get('medicinalproduct', '') for d in drugs
                                        if d.get('medicinalproduct')])
            reaction_names = ', '.join([r.get('reactionmeddrapt', '') for r in reactions
                                        if r.get('reactionmeddrapt')])
            if drug_names and reaction_names:
                text = (f"drug_name: {drug_names}\nadverse_reactions: {reaction_names}\n"
                        f"serious: {event.get('serious', 'unknown')}\n")
                docs.append({'id': str(idx), 'text': text, 'source': 'FDA Adverse Events',
                             'drug_name': drug_names[:50]})
                idx += 1
        print(f"  ✓ {filename}: 累計 {idx} 筆")
    except FileNotFoundError:
        print(f"  ⚠ 找不到 {filename}，跳過")
    except (json.JSONDecodeError, KeyError) as e:
        print(f"  ⚠ {filename} 解析錯誤: {e}，跳過")

# ── 4. PubMed ────────────────────────────────────────────────────────────────
print("載入 PubMed...")
# 🔧 FIX: 補 try/except，原本沒有保護
try:
    with open('pubmed.json') as f:
        data = json.load(f)
    for article in data['articles']:
        text = (f"title: {article['title']}\njournal: {article['journal']}\n"
                f"date: {article['date']}\nauthors: {article['authors']}\n"
                f"keyword: {article['keyword']}\n")
        docs.append({'id': str(idx), 'text': text, 'source': 'PubMed',
                     'drug_name': article['journal'][:50]})
        idx += 1
    print(f"  ✓ pubmed.json: 累計 {idx} 筆")
except FileNotFoundError:
    print("  ⚠ 找不到 pubmed.json，跳過")
except (json.JSONDecodeError, KeyError) as e:
    print(f"  ⚠ pubmed.json 解析錯誤: {e}，跳過")

# ── 5. FDA Safety ────────────────────────────────────────────────────────────
print("載入 FDA Safety...")
# 🔧 FIX: 補 try/except，原本沒有保護
try:
    with open('fda_safety.json') as f:
        data = json.load(f)
    for item in data['results']:
        product        = item.get('product_description', '')
        reason         = item.get('reason_for_recall', '')
        classification = item.get('classification', '')
        if product and reason:
            text = (f"product: {product[:300]}\nreason_for_recall: {reason[:300]}\n"
                    f"classification: {classification}\n")
            docs.append({'id': str(idx), 'text': text, 'source': 'FDA Safety',
                         'drug_name': product[:50]})
            idx += 1
    print(f"  ✓ fda_safety.json: 累計 {idx} 筆")
except FileNotFoundError:
    print("  ⚠ 找不到 fda_safety.json，跳過")
except (json.JSONDecodeError, KeyError) as e:
    print(f"  ⚠ fda_safety.json 解析錯誤: {e}，跳過")

# ── 6. Guidelines ────────────────────────────────────────────────────────────
print("載入 Guidelines...")
# 🔧 FIX: 補 try/except，原本沒有保護
try:
    with open('guidelines.json') as f:
        data = json.load(f)
    for item in data['guidelines']:
        docs.append({'id': str(idx), 'text': item['text'],
                     'source': item['source'], 'drug_name': item['name']})
        idx += 1
    print(f"  ✓ guidelines.json: 累計 {idx} 筆")
except FileNotFoundError:
    print("  ⚠ 找不到 guidelines.json，跳過")
except (json.JSONDecodeError, KeyError) as e:
    print(f"  ⚠ guidelines.json 解析錯誤: {e}，跳過")

# ── 去重 ─────────────────────────────────────────────────────────────────────
print(f"\n去重中（原始 {len(docs)} 筆）...")
seen = set()
unique_docs = []
for d in docs:
    if d['text'] not in seen:
        seen.add(d['text'])
        unique_docs.append(d)
print(f"去重後 {len(unique_docs)} 筆（移除 {len(docs) - len(unique_docs)} 筆重複）")

for i, d in enumerate(unique_docs):
    d['id'] = str(i)

# ── 建向量資料庫 ──────────────────────────────────────────────────────────────
print("\n建立向量資料庫...")
# 🔧 FIX: 與 app.py 同步換成多語言模型
model = SentenceTransformer('BAAI/bge-m3')

client = chromadb.PersistentClient(path="./chroma_db")
try:
    client.delete_collection("drugs")
    print("  已刪除舊 collection")
except Exception:
    pass
collection = client.create_collection("drugs")

batch_size = 100
total = len(unique_docs)
for i in range(0, total, batch_size):
    batch = unique_docs[i:i + batch_size]
    embeddings = model.encode([d['text'] for d in batch]).tolist()
    collection.add(
        documents =[d['text']      for d in batch],
        embeddings=embeddings,
        ids       =[d['id']        for d in batch],
        metadatas =[{'source': d['source'], 'drug_name': d['drug_name']} for d in batch],
    )
    # 🔧 FIX: 每 1000 筆顯示一次進度（原本每 5000 筆，太稀疏）
    if (i + batch_size) % 1000 < batch_size or (i + batch_size) >= total:
        done = min(i + batch_size, total)
        print(f"  進度：{done}/{total}（{done*100//total}%）")

print(f"\n✅ 完成，共 {total} 筆資料")
counter = Counter(d['source'] for d in unique_docs)
for source, count in sorted(counter.items(), key=lambda x: -x[1]):
    print(f"  {source}: {count} 筆")

#!/usr/bin/env python3
"""將 TFDA 開放授權「藥品仿單或外盒資料集」(InfoId=39) 索引補進 RAG。
資料：29835 筆全台藥品（許可證字號/中英文品名/仿單PDF連結），政府開放授權第1版。
- 每筆生成知識條目，含仿單圖檔連結（可供後續抓 PDF）
- source = "Taiwan TFDA Drug Label Index"
"""
import zipfile, re, os, chromadb
from sentence_transformers import SentenceTransformer

BASE = os.path.dirname(os.path.abspath(__file__))
ZIP = os.path.join(BASE, "rag", "tw_data", "tfda_labels.json")
client = chromadb.PersistentClient(path=os.path.join(BASE, "chroma_db"))
col = client.get_collection("drugs")
model = SentenceTransformer("BAAI/bge-m3")

print("解壓 XML ...", flush=True)
z = zipfile.ZipFile(ZIP)
xml = z.read(z.namelist()[0]).decode("utf-8", "ignore")

def cdata(block, tag):
    m = re.search(rf"<{tag}><!\[CDATA\[(.*?)\]\]></{tag}>", block, re.DOTALL)
    if m: return m.group(1).strip()
    m2 = re.search(rf"<{tag}>(.*?)</{tag}>", block, re.DOTALL)
    return m2.group(1).strip() if m2 else ""

rows = re.findall(r"<rows>(.*?)</rows>", xml, re.DOTALL)
print(f"仿單索引筆數: {len(rows)}", flush=True)

CHUNK, OVER = 900, 120
def chunks(text):
    text = re.sub(r"\s+", " ", text).strip()
    out, i = [], 0
    while i < len(text):
        seg = text[i:i+CHUNK].strip()
        if seg: out.append(seg)
        if i+CHUNK >= len(text): break
        i += CHUNK - OVER
    return out

added = 0; docs=[]; ids=[]; metas=[]; seq=0
TEST_LIMIT = int(__import__("os").environ.get("TEST_LIMIT", "0")) or len(rows)
for i, block in enumerate(rows[:TEST_LIMIT]):
    try:
        cn = cdata(block, "中文品名")
        en = cdata(block, "英文品名")
        lic = cdata(block, "許可證字號")
        pdf = cdata(block, "仿單圖檔連結")
        if not cn and not en:
            continue
        text = f"台灣藥品仿單：{cn}（{en}）\n"
        if lic: text += f"許可證字號：{lic}\n"
        if pdf: text += f"仿單PDF：{pdf}\n"
        chs = chunks(text)
        if not chs: continue
        for ci, c in enumerate(chs):
            ids.append(f"tfl_{i}::{ci}")
            docs.append(c)
            metas.append({"source":"Taiwan TFDA Drug Label Index","drug_name":cn or en,"guideline_cat":"taiwan_tfda_label"})
        if len(docs) >= 2000:
            col.add(documents=docs, ids=ids, metadatas=metas, embeddings=model.encode(docs).tolist())
            added += len(docs); docs=[]; ids=[]; metas=[]
            print(f"批次寫入 2000 段（累計 {added}），處理 {i+1} 筆", flush=True)
    except Exception as e:
        print(f"⚠️ 第 {i} 筆錯誤: {str(e)[:120]}", flush=True)
        continue

if docs:
    col.add(documents=docs, ids=ids, metadatas=metas, embeddings=model.encode(docs).tolist())
    added += len(docs)
print(f"\nDONE 共補入 {added} 段 TFDA 仿單索引（{len(rows)} 筆）", flush=True)
print(f"ChromaDB 現有 {col.count()} 筆", flush=True)

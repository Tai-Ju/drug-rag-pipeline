#!/usr/bin/env python3
"""第二步：抓 TFDA 仿單前 N 筆的 PDF 正文補進 RAG。
從 tfda_labels.xml 提取前 N 筆的仿單PDF連結，下載轉文字。
- 含延遲與錯誤跳過
- source = "Taiwan TFDA Drug Label Fulltext"
"""
import zipfile, re, os, ssl, urllib.request, time, chromadb
from sentence_transformers import SentenceTransformer
import fitz

BASE = os.path.dirname(os.path.abspath(__file__))
ZIP = os.path.join(BASE, "rag", "tw_data", "tfda_labels.json")
LIMIT = int(__import__("sys").argv[1]) if len(__import__("sys").argv)>1 else 3000
DELAY = 0.03
ctx = ssl.create_default_context(); ctx.check_hostname=False; ctx.verify_mode=ssl.CERT_NONE

client = chromadb.PersistentClient(path=os.path.join(BASE, "chroma_db"))
col = client.get_collection("drugs")
model = SentenceTransformer("BAAI/bge-m3")

z = zipfile.ZipFile(ZIP)
xml = z.read(z.namelist()[0]).decode("utf-8", "ignore")
rows = re.findall(r"<rows>(.*?)</rows>", xml, re.DOTALL)

def cdata(block, tag):
    m = re.search(rf"<{tag}><!\[CDATA\[(.*?)\]\]></{tag}>", block, re.DOTALL)
    if m: return m.group(1).strip()
    m2 = re.search(rf"<{tag}>(.*?)</{tag}>", block, re.DOTALL)
    return m2.group(1).strip() if m2 else ""

# 取前 LIMIT 筆有 PDF 連結的
targets = []
for block in rows:
    pdf = cdata(block, "仿單圖檔連結")
    cn = cdata(block, "中文品名")
    if pdf and cn:
        targets.append((cn, pdf))
    if len(targets) >= LIMIT:
        break
print(f"待抓 PDF：{len(targets)} 筆（上限 {LIMIT}）", flush=True)

added=0; docs=[]; ids=[]; metas=[]; seq=0
for idx,(cn,pdf) in enumerate(targets):
    try:
        req=urllib.request.Request(pdf, headers={"User-Agent":"Mozilla/5.0"})
        data=urllib.request.urlopen(req, timeout=40, context=ctx).read()
        doc=fitz.open(stream=data, filetype="pdf")
        txt="\n".join(p.get_text() for p in doc)
        txt=re.sub(r"\s+"," ",txt).strip()
        if len(txt) < 200:
            continue
        gid=f"tfp_{idx}"
        # 切塊
        CH=900; OV=120; i=0
        while i < len(txt):
            seg=txt[i:i+CH].strip()
            if seg:
                ids.append(f"{gid}::{i//(CH-OV)}")
                docs.append(f"台灣藥品仿單全文：{cn}\n{seg}")
                metas.append({"source":"Taiwan TFDA Drug Label Fulltext","drug_name":cn,"guideline_cat":"taiwan_tfda_full"})
            if i+CH >= len(txt): break
            i += CH-OV
        if len(docs) >= 1000:
            col.add(documents=docs,ids=ids,metadatas=metas,embeddings=model.encode(docs).tolist())
            added+=len(docs); docs=[]; ids=[]; metas=[]
            print(f"已寫入 {added} 段（{idx+1}/{len(targets)} 筆）", flush=True)
    except Exception as e:
        pass
    time.sleep(DELAY)
if docs:
    col.add(documents=docs,ids=ids,metadatas=metas,embeddings=model.encode(docs).tolist())
    added+=len(docs)
print(f"\nDONE 共補入 {added} 段 TFDA 仿單全文（{len(targets)} 筆）", flush=True)
print(f"ChromaDB 現有 {col.count()} 筆", flush=True)

#!/usr/bin/env python3
"""將 TFDA「全部藥品許可證資料集」（開放資料 InfoId=36，政府資料開放授權條款第1版）補進 RAG。

和現有的「Taiwan TFDA Drug Label Index」（InfoId=39，只有品名與仿單連結）不同，
這份資料集有中文的 適應症、用法用量、主成分略述，可補強中文問題的檢索。
資料來源線索：Taiwan Health MCP（healthymind-tech/Taiwan-Health-MCP，docs/datasets.md §7）。

使用方式：
  1. 到 https://data.fda.gov.tw 搜尋「全部藥品許可證資料集」，下載 CSV（或 ZIP），
     放到 rag/tw_data/ ，檔名以 36 開頭（例如 36_2.csv 或 36.zip）。
  2. 先試跑（不寫入）：  DRY_RUN=1 python3 add_tfda_licenses.py
  3. 正式寫入：          python3 add_tfda_licenses.py
     會先把 chroma_db 備份到 chroma_db_before_tfda_license（已存在就不重複備份）。
  重跑時會先刪除舊的 tfdl_ 片段再寫入，不會重複。

篩選規則（寫進論文 3.3 時可直接引用）：
  - 本資料集即西藥許可證；只收許可證種類為「製劑」或「菌疫」（排除原料藥、體外試劑、衛生材料等）
  - 排除藥品類別為製劑原料者；只收未註銷／未廢止、適應症不為空的許可證
  - 同成分、同適應症、同用法用量的學名藥合併成一筆，列出所有品名，避免檢索被重複內容洗版
"""
import csv, glob, io, os, re, shutil, sys, zipfile
from collections import OrderedDict

BASE = os.path.dirname(os.path.abspath(__file__))
TW = os.path.join(BASE, "rag", "tw_data")
DB = os.path.join(BASE, "chroma_db")
BACKUP = os.path.join(BASE, "chroma_db_before_tfda_license")
SOURCE = "Taiwan TFDA License Open Data"   # 與舊的 add_tw_licenses.py（爬蟲版）區分
DRY = os.environ.get("DRY_RUN") == "1"
TEST_LIMIT = int(os.environ.get("TEST_LIMIT", "0"))
CHUNK, OVER = 900, 120          # 與其他來源相同（3.3 步驟3）


def read_text(raw: bytes) -> str:
    for enc in ("utf-8-sig", "cp950", "big5"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "ignore")


def load_rows():
    files = sorted(glob.glob(os.path.join(TW, "36*.csv")) + glob.glob(os.path.join(TW, "36*.zip")))
    if not files:
        sys.exit(f"找不到資料檔：請把 TFDA 全部藥品許可證資料集放到 {TW}/ ，檔名以 36 開頭")
    rows = []
    for f in files:
        blobs = []
        if f.endswith(".zip"):
            with zipfile.ZipFile(f) as z:
                blobs = [z.read(n) for n in z.namelist() if n.lower().endswith(".csv")]
        else:
            blobs = [open(f, "rb").read()]
        for b in blobs:
            rows += list(csv.DictReader(io.StringIO(read_text(b))))
        print(f"讀入 {os.path.basename(f)}，累計 {len(rows)} 筆", flush=True)
    return rows


def g(r, *keys):
    for k in keys:
        v = (r.get(k) or "").strip()
        if v:
            return re.sub(r"\s+", " ", v)
    return ""


def chunks(text):
    out, i = [], 0
    while i < len(text):
        seg = text[i:i + CHUNK].strip()
        if seg:
            out.append(seg)
        if i + CHUNK >= len(text):
            break
        i += CHUNK - OVER
    return out


rows = load_rows()
KEEP_KIND = ("製劑", "菌疫")
stats = {"總筆數": len(rows), "非製劑或菌疫": 0, "製劑原料": 0, "已註銷或廢止": 0, "無適應症": 0}
groups = OrderedDict()
for r in rows:
    kind = re.sub(r"\s", "", g(r, "許可證種類"))   # 原始值含全形空白，如「製　劑」
    if kind not in KEEP_KIND:
        stats["非製劑或菌疫"] += 1; continue
    if "原料" in g(r, "藥品類別"):
        stats["製劑原料"] += 1; continue
    if g(r, "註銷狀態"):
        stats["已註銷或廢止"] += 1; continue
    ind = g(r, "適應症")
    if not ind:
        stats["無適應症"] += 1; continue
    ing = "；".join(OrderedDict.fromkeys(x.strip() for x in re.split(r";+", g(r, "主成分略述")) if x.strip()))
    use = g(r, "用法用量")
    key = (ing.lower(), ind, use)
    grp = groups.setdefault(key, {"ing": ing, "ind": ind, "use": use, "items": []})
    grp["items"].append({
        "cn": g(r, "中文品名"), "en": g(r, "英文品名"), "lic": g(r, "許可證字號"),
        "form": g(r, "劑型"), "ctrl": g(r, "管制藥品分類級別"), "valid": g(r, "有效日期"),
    })

stats["納入許可證"] = sum(len(v["items"]) for v in groups.values())
stats["合併後筆數"] = len(groups)

docs, ids, metas = [], [], []
for gi, grp in enumerate(groups.values()):
    if TEST_LIMIT and gi >= TEST_LIMIT:
        break
    first = grp["items"][0]
    names = list(OrderedDict.fromkeys(f"{x['cn']}（{x['en']}）" if x["en"] else x["cn"] for x in grp["items"]))
    forms = "、".join(OrderedDict.fromkeys(x["form"] for x in grp["items"] if x["form"]))
    ctrl = next((x["ctrl"] for x in grp["items"] if x["ctrl"]), "")
    text = f"台灣藥品許可證：{names[0]}\n"
    if grp["ing"]:
        text += f"主成分：{grp['ing']}\n"
    if forms:
        text += f"劑型：{forms}\n"
    text += f"適應症：{grp['ind']}\n"
    if grp["use"]:
        text += f"用法用量：{grp['use']}\n"
    if ctrl:
        text += f"管制藥品分類：{ctrl}\n"
    text += f"許可證字號：{first['lic']}"
    if len(names) > 1:
        more = "、".join(names[1:20]) + ("等" if len(names) > 20 else "")
        text += f"\n同成分同適應症之其他品項（共{len(names)}項）：{more}"
    for ci, c in enumerate(chunks(text)):
        ids.append(f"tfdl_{gi}::{ci}")
        docs.append(c)
        metas.append({"source": SOURCE, "drug_name": first["cn"] or first["en"],
                      "license_id": first["lic"], "n_products": len(names),
                      "guideline_cat": "taiwan_tfda_license"})

for k, v in stats.items():
    print(f"{k}：{v}")
print(f"將寫入片段數：{len(docs)}")
print("\n── 範例 ──\n" + (docs[0] if docs else "（無）"))
if DRY:
    print("\nDRY_RUN=1：只檢查，未寫入資料庫。")
    sys.exit(0)

if not os.path.exists(BACKUP):
    print(f"備份 chroma_db → {os.path.basename(BACKUP)} ...", flush=True)
    shutil.copytree(DB, BACKUP)

import chromadb
from sentence_transformers import SentenceTransformer

col = chromadb.PersistentClient(path=DB).get_collection("drugs")
old = col.get(where={"source": SOURCE}, include=[])["ids"]
if old:
    for i in range(0, len(old), 5000):
        col.delete(ids=old[i:i + 5000])
    print(f"已刪除舊的 {len(old)} 段 {SOURCE}", flush=True)

model = SentenceTransformer("BAAI/bge-m3")
B = 1000
for i in range(0, len(docs), B):
    col.add(documents=docs[i:i + B], ids=ids[i:i + B], metadatas=metas[i:i + B],
            embeddings=model.encode(docs[i:i + B]).tolist())  # 與其他 add_*.py 相同
    print(f"寫入 {min(i + B, len(docs))}/{len(docs)}", flush=True)
print(f"\nDONE：補入 {len(docs)} 段 {SOURCE}；ChromaDB 現有 {col.count()} 筆", flush=True)

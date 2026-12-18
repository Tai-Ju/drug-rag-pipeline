#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把程式上傳到 Hugging Face（私人 repo）。只上傳白名單內的檔案，
資料庫、原始資料、有著作權的 PDF、正式案例與實驗結果都不會上傳。
用法：python push_to_hf.py          先看會上傳哪些檔案
      python push_to_hf.py --push   確認後實際上傳
"""
import sys, glob, os
REPO = "ruru0116/local-llm-pharmacy-rag"
ALLOW = ["*.py", "README.md", ".gitignore", "index.html", "demo.html",
         "cases/README.md", "cases/cases_pretest.json", "cases/cases_dev.json",
         "cases/cases_formal_template.json", "rag/fda_labels/build_log.json"]
files = sorted({f for p in ALLOW for f in glob.glob(p)})
total = sum(os.path.getsize(f) for f in files)
print(f"將上傳 {len(files)} 個檔案（共 {total/1e6:.1f} MB）到 {REPO}：")
for f in files: print("  ", f)
if "--push" not in sys.argv:
    print("\n以上是預覽，尚未上傳。確認無誤後執行：python push_to_hf.py --push")
    sys.exit()
from huggingface_hub import HfApi
api = HfApi()
print("登入帳號：", api.whoami()["name"])
api.create_repo(REPO, private=True, exist_ok=True)
api.upload_folder(repo_id=REPO, folder_path=".", allow_patterns=ALLOW,
                  commit_message="依論文第三章重構：共用檢索核心、實驗流程、FDA 標籤全文重建")
print(f"✅ 已上傳：https://huggingface.co/{REPO}")

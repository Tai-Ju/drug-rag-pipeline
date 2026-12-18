#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把靜態展示頁推到 Hugging Face 的靜態 Space（免費）。
  demo.html  → Space 首頁（index.html）
  index.html → 流程圖頁（pipeline.html）
用法：python push_space.py            預覽，不上傳
      python push_space.py --push     上傳，Space 設為私人（只有你登入後看得到）
      python push_space.py --push --public   上傳並公開（任何人有網址就能看）
"""
import sys, os
SPACE = "ruru0116/drug-rag-demo"
FILES = {"demo.html": "index.html", "index.html": "pipeline.html"}
CARD = """---
title: DrugRAG Demo
emoji: 💊
colorFrom: blue
colorTo: green
sdk: static
pinned: false
---

地端用藥建議系統的靜態展示頁。此頁面為介面展示，不連接後端，無法即時提問。
僅供學術研究，不可作為臨床決策依據。
"""
public = "--public" in sys.argv
print(f"目標 Space：{SPACE}（{'公開' if public else '私人'}）")
for src, dst in FILES.items():
    if not os.path.exists(src):
        sys.exit(f"找不到 {src}")
    print(f"  {src}（{os.path.getsize(src)/1e3:.0f} KB）→ {dst}")
print("  README.md（Space 設定）")
if "--push" not in sys.argv:
    print("\n以上是預覽，尚未上傳。")
    sys.exit()
from huggingface_hub import HfApi
api = HfApi()
print("登入帳號：", api.whoami()["name"])
api.create_repo(SPACE, repo_type="space", space_sdk="static", private=not public, exist_ok=True)
try:
    api.update_repo_settings(SPACE, repo_type="space", private=not public)
except AttributeError:                       # 舊版 huggingface_hub
    api.update_repo_visibility(SPACE, repo_type="space", private=not public)
api.upload_file(path_or_fileobj=CARD.encode("utf-8"), path_in_repo="README.md", repo_id=SPACE, repo_type="space")
for src, dst in FILES.items():
    html = open(src, encoding="utf-8").read()
    if src == "index.html":                  # 流程圖頁裡連到展示頁的連結，改成新的檔名
        html = html.replace('href="demo.html"', 'href="index.html"')
    api.upload_file(path_or_fileobj=html.encode("utf-8"), path_in_repo=dst, repo_id=SPACE, repo_type="space")
print(f"✅ 完成：https://huggingface.co/spaces/{SPACE}")

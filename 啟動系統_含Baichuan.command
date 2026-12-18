#!/bin/bash
# 啟動論文系統（含 Baichuan-M2 32B）。雙擊即可執行。
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
echo "== 1. 確認 Ollama 已啟動 =="
if ! curl -s http://localhost:11434/api/tags >/dev/null; then
  open -a Ollama 2>/dev/null || (ollama serve >/tmp/ollama.log 2>&1 &)
  for i in $(seq 1 30); do curl -s http://localhost:11434/api/tags >/dev/null && break; sleep 1; done
fi
echo "== 2. 確認 Baichuan-M2 32B =="
SRC="hf.co/bartowski/baichuan-inc_Baichuan-M2-32B-GGUF:Q4_K_M"
if ollama list | grep -q "^baichuan-m2:32b"; then
  echo "已安裝 baichuan-m2:32b"
else
  echo "下載 $SRC（約 20GB，需要一段時間）..."
  ollama pull "$SRC" && ollama cp "$SRC" baichuan-m2:32b && echo "已建立 baichuan-m2:32b"
fi
echo "== 2b. 確認 MedGemma 27B（text-only，Ollama 版）=="
MSRC="hf.co/unsloth/medgemma-27b-text-it-GGUF:Q4_K_M"
if ollama list | grep -q "^medgemma:27b-text"; then
  echo "已安裝 medgemma:27b-text"
else
  echo "下載 $MSRC（約 16.5GB）..."
  ollama pull "$MSRC" && ollama cp "$MSRC" medgemma:27b-text && echo "已建立 medgemma:27b-text"
fi
echo "== 3. 其他模型 =="
ollama list
echo "== 4. 啟動系統：http://localhost:8000 =="
for pid in $(lsof -ti tcp:8000 -sTCP:LISTEN 2>/dev/null); do
  if ps -o command= -p "$pid" | grep -q "app.py"; then
    echo "關閉舊的系統程序（PID $pid）"; kill "$pid"; sleep 2
  else
    echo "⚠️ port 8000 被其他程式使用："; ps -o pid=,command= -p "$pid"
  fi
done
(sleep 60; open http://localhost:8000) &
python3 app.py

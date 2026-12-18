# -*- coding: utf-8 -*-
"""
裁判模型呼叫（3.6.6、3.7.4）。
金鑰由環境變數讀取：預設 OPENAI_API_KEY / ANTHROPIC_API_KEY（OpenAI 相容服務可另設 OPENAI_BASE_URL）；
裁判設定可用 api_key_env、base_url_env 指定各自的環境變數，讓兩個裁判走不同服務。
只會送出模擬案例、公開來源片段與模型輸出。
"""
import os, time, requests
import experiment_config as C


def _post(url, headers, body, timeout=300):
    r = requests.post(url, headers=headers, json=body, timeout=timeout)
    return r.status_code, (r.json() if r.headers.get("content-type", "").startswith("application/json") else {"raw": r.text})


def chat(cfg, prompt, max_tokens=None, temperature=C.TEMPERATURE):
    """回傳 dict：output、total_s、prompt_tokens、output_tokens、model_version、notes。"""
    provider, model = cfg.get("provider"), cfg.get("model")
    if not provider or not model:
        raise RuntimeError("experiment_config.py 的雲端模型尚未設定（provider / model）")
    max_tokens = max_tokens or C.MAX_TOKENS
    notes = []
    t0 = time.perf_counter()

    if provider == "anthropic":
        key = os.environ["ANTHROPIC_API_KEY"]
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        body = {"model": model, "max_tokens": max_tokens, "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}]}
        code, js = _post("https://api.anthropic.com/v1/messages", headers, body)
        if code == 400 and "temperature" in str(js):
            body.pop("temperature"); notes.append("此模型不接受 temperature 參數，已省略")
            code, js = _post("https://api.anthropic.com/v1/messages", headers, body)
        if code != 200:
            raise RuntimeError(f"Anthropic API {code}: {str(js)[:300]}")
        out = "".join(b.get("text", "") for b in js.get("content", []) if b.get("type") == "text")
        usage = js.get("usage", {})
        notes.append("此 API 不提供隨機種子設定")
        res = {"prompt_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
               "model_version": js.get("model", model)}

    elif provider == "openai":
        key = os.environ[cfg.get("api_key_env") or "OPENAI_API_KEY"]
        base = (os.getenv(cfg.get("base_url_env") or "OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        headers = {"Authorization": f"Bearer {key}", "content-type": "application/json"}
        body = {"model": model, "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature, "seed": C.SEED, "max_completion_tokens": max_tokens}
        code, js = _post(f"{base}/chat/completions", headers, body)
        for field in ("temperature", "seed", "max_completion_tokens"):
            if code == 400 and field in str(js) and field in body:
                val = body.pop(field)
                if field == "max_completion_tokens":
                    body["max_tokens"] = val
                notes.append(f"此模型不接受 {field} 參數，已調整")
                code, js = _post(f"{base}/chat/completions", headers, body)
        if code != 200:
            raise RuntimeError(f"OpenAI API {code}: {str(js)[:300]}")
        out = js["choices"][0]["message"].get("content") or ""
        usage = js.get("usage", {})
        res = {"prompt_tokens": usage.get("prompt_tokens"), "output_tokens": usage.get("completion_tokens"),
               "model_version": js.get("model", model)}
    else:
        raise RuntimeError(f"不支援的 provider：{provider}（請用 openai 或 anthropic）")

    total = time.perf_counter() - t0
    res.update(raw=out, output=out.strip(), total_s=round(total, 3), ttft_s=None,
               tokens_per_s=None, memory_gb=None, notes=notes,
               called_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    return res

#!/usr/bin/env python3
"""測試 TFDA 仿單平台(mcp.fda.gov.tw) 單筆抓取流程：
GET /im 拿 CSRF token + cookie -> POST 搜尋 -> 取仿單連結 -> 抓仿單正文
"""
import urllib.request, ssl, re
from urllib.parse import urlencode
ctx = ssl.create_default_context(); ctx.check_hostname=False; ctx.verify_mode=ssl.CERT_NONE

def get(url, headers=None, data=None, cookies=""):
    h = {"User-Agent":"Mozilla/5.0", "Cookie": cookies}
    if headers: h.update(headers)
    req = urllib.request.Request(url, data=data, headers=h)
    resp = urllib.request.urlopen(req, timeout=30, context=ctx)
    return resp.read().decode("utf-8","ignore"), resp.headers

html, hdrs = get("https://mcp.fda.gov.tw/im")
m = re.search(r'name="__RequestVerificationToken"[^>]*value="([^"]+)"', html)
tok = m.group(1) if m else ""
ck = hdrs.get("Set-Cookie", "").split(";")[0]
print("token:", bool(tok), "| cookie:", ck[:30])

data = urlencode({
    "__RequestVerificationToken": tok,
    "s_cname": "二甲雙胍", "s_ename": "", "s_licence": "",
    "rdType": "", "advanceSearch": "false", "s_limit": "10"
}).encode()
r2, _ = get("https://mcp.fda.gov.tw/im",
            headers={"Referer":"https://mcp.fda.gov.tw/im","Cookie":ck},
            data=data)
print("搜尋結果字數:", len(r2))
links = re.findall(r'im_detail_1/([^\"\s?]+)', r2)
print("仿單連結數:", len(links))
for l in links[:5]:
    print("  ", l[:70])

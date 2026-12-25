"""KXPJMEMERGENCY-26DEC31: days with a Max Gen Emergency / Load Management Alert (EEA 1), from PJM's public Postings Report form
(31-day windows, one request each). Prints the per-window table rows."""
import re, html, time, datetime as dt, requests
U = "https://emergencyprocedures.pjm.com/ep/pages/public/postingsreport.jsf"
s = requests.Session(); s.headers["User-Agent"] = "quant-sports-research/1.0 (read-only)"
t = s.get(U, timeout=60).text
pri = [html.unescape(v) for v in re.findall(r'name="searchForm:priorities"[^>]*value="(MessagePriority[^"]+)"', t)]
print("priorities", len(pri), pri[1:2])
cl = lambda q: html.unescape(re.sub(r"\s+", " ", re.sub("<[^>]+>", " ", q))).strip()
a = dt.date(2026, 1, 1)
while a <= dt.date(2026, 12, 25):
    b = min(a + dt.timedelta(29), dt.date(2026, 12, 25))
    vs = re.findall(r'(?:name="javax.faces.ViewState"[^>]*value="|ViewState[^>]*><!\[CDATA\[)([^"\]]+)', t)[-1]
    d = {"javax.faces.partial.ajax": "true", "javax.faces.source": "searchForm:btnSubmit", "javax.faces.partial.execute": "@all", "javax.faces.partial.render": "frmTable searchForm",
         "searchForm:btnSubmit": "searchForm:btnSubmit", "searchForm": "searchForm", "searchForm:fromDate_input": f"{a:%m/%d/%Y}", "searchForm:toDate_input": f"{b:%m/%d/%Y}", "javax.faces.ViewState": vs, "searchForm:priorities": pri}
    r = s.post(U, data=d, headers={"Faces-Request": "partial/ajax", "X-Requested-With": "XMLHttpRequest"}, timeout=90)
    x = r.text; rows = [[cl(c) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", q, flags=re.S)] for q in re.findall(r"<tr[^>]*>(.*?)</tr>", x, flags=re.S)]
    m = [q for q in rows if q and "Load Management Alert" in q[0]]
    print(a, b, r.status_code, len(x), "rows", len(rows), "| MaxGen alert:", [[c for c in q if c not in ("", "0")] for q in m][:3])
    h = max(rows, key=len) if rows else []
    [print("     ", q[0][:60], [(i, c) for i, c in enumerate(q) if i and c not in ("", "0")], "ncol", len(q)) for q in m]
    if False: print("   header", (rows[0] if rows else None) and rows[0][:8]); print("   ", re.search(r"(?i)(error|warn)[^<]{0,150}", x) and re.search(r"(?i)(error|warn)[^<]{0,150}", x)[0][:200])
    if "ViewState" in x: t = x
    a = b + dt.timedelta(1); time.sleep(1.5)

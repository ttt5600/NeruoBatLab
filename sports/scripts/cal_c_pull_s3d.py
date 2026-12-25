import urllib.request,gzip,re,time,json,collections
UA={"User-Agent":"fund-research bot (research use)"}; out=collections.defaultdict(list)
for y in range(1994,2022):
    for q in range(1,5):
        u=f"https://www.sec.gov/Archives/edgar/full-index/{y}/QTR{q}/form.gz"
        for k in range(3):
            try: t=gzip.decompress(urllib.request.urlopen(urllib.request.Request(u,headers=UA),timeout=60).read()).decode('latin-1'); break
            except Exception as e: t=''; time.sleep(3)
        n=0
        for l in t.splitlines():
            if l.startswith('S-3D') or l.startswith('S-3DPOS'):
                m=re.search(r'\s(\d{1,10})\s+(\d{4}-\d\d-\d\d|\d{8})\s+edgar',l)
                if m: out[m.group(1)].append(m.group(2)); n+=1
        print(y,q,len(t),n,flush=True); time.sleep(.5)
json.dump(out,open('/tmp/calx/c/s3d.json','w'))

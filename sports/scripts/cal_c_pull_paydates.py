import pandas as pd, glob, os, json, re, time, urllib.request
UA={"User-Agent":"fund-research bot (research use)"}; Q=[]
for f in sorted(glob.glob('/tmp/calx/c/px/*.parquet')):
    d=pd.read_parquet(f); x=d[d.Dividends>0]; y=(x.Dividends/d.Close.shift(1).reindex(x.index)); 
    if (y>=0.01).sum()>=4: Q.append(os.path.basename(f)[:-8])
print("qualifying",len(Q),flush=True); out={}
for i,t in enumerate(Q):
    try:
        h=urllib.request.urlopen(urllib.request.Request(f"https://dividendhistory.org/payout/{t.replace('-','.')}/",headers=UA),timeout=30).read().decode('utf8','ignore')
        s=re.sub(r'\s+',' ',re.sub(r'<[^>]+>',' ',h)); out[t]=re.findall(r'(\d{4}-\d\d-\d\d) (\d{4}-\d\d-\d\d) \$([\d.]+)(?: (unconfirmed))?',s)
    except Exception as e:
        out[t]=None; print(t,str(e)[:60],flush=True)
    if i%25==0: json.dump(out,open('/tmp/calx/c/pay.json','w')); print(i,t,len(out[t] or []),flush=True)
    time.sleep(1.5)
json.dump(out,open('/tmp/calx/c/pay.json','w')); print("DONE",len(out),flush=True)

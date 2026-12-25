import pandas as pd, yfinance as yf, io, urllib.request, json, time, os
UA={"User-Agent":"fund-research bot (research use)"}; T=set()
for p in ["List_of_S%26P_500_companies","List_of_S%26P_400_companies","List_of_S%26P_600_companies"]:
    h=urllib.request.urlopen(urllib.request.Request("https://en.wikipedia.org/wiki/"+p,headers=UA),timeout=30).read().decode()
    for d in pd.read_html(io.StringIO(h)):
        c=[x for x in d.columns if str(x) in("Symbol","Ticker symbol","Ticker")]
        if c and len(d)>300: T|=set(d[c[0]].astype(str).str.replace(".","-",regex=False)); print(p,len(d))
X="ARCC MAIN PSEC FSK GBDC HTGC TSLX OBDC NMFC BBDC CSWC GAIN GLAD TCPC PFLT PNNT SLRC MFIC OCSL CGBD BKCC FDUS TRIN SAR GECC OFS MRCC SCM HRZN PTMN WHF OXSQ TPVG AGNC NLY STWD BXMT ARI RITM TWO CIM MFA PMT DX ARR ORC IVR EFC MITT NYMT KREF TRTX LADR ACRE GPMT CHMI AOMR EPD ET MPLX PAA PAGP WES SUN CQP USAC DKL GEL NS CAPL GLP SPH ARLP NRP BSM DMLP AB IEP O NNN OHI MPW GOOD LAND LTC UHT WPC EPR SBRA VTR GTY".split()
T=sorted(T|set(X)); print("tickers",len(T)); json.dump(T,open('/tmp/calx/c/tickers.json','w'))
os.makedirs('/tmp/calx/c/px',exist_ok=True); n=0
for i in range(0,len(T),80):
    d=yf.download(T[i:i+80],start="1995-06-01",end="2022-01-01",auto_adjust=False,actions=True,group_by="ticker",threads=True,progress=False)
    for t in T[i:i+80]:
        try: s=d[t].dropna(subset=["Close"])
        except KeyError: continue
        if len(s)>250 and (s.Dividends>0).sum()>=4: s.to_parquet(f'/tmp/calx/c/px/{t}.parquet'); n+=1
    print(i,n,flush=True); time.sleep(1)

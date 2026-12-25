"""Build traded_markets.parquet (parsed tickers, MRMS row/col) and cells.parquet from the market listing."""
import json, gzip
from rcv_common import *
import pandas as pd
rows=[]
for s in SERIES:
    try:
        with gzip.open(RAW/f"markets_{s}.jsonl.gz",'rt') as g:
            for l in g:
                m=json.loads(l)
                if float(m["volume_fp"] or 0)>0: rows.append({**m,**parse_ticker(m["ticker"])})
    except (EOFError,FileNotFoundError): pass
d=pd.DataFrame(rows).drop_duplicates("ticker",keep="last")
la=(d.lat*1000).round().astype(int); lo=(d.lon*1000).round().astype(int)
d["row"]=5500-1-la//10; d["col"]=(lo+130000)//10
print(len(d), d.groupby("series").size().to_dict(), "cells", len(d[["row","col"]].drop_duplicates()))
d.to_parquet(RAW/"traded_markets.parquet"); d[["row","col"]].drop_duplicates().to_parquet(RAW/"cells.parquet")

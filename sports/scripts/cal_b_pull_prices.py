import yfinance as yf, json, time, sys
T="""NPI NPP NPM NMA NMO NIO NQM NQS NQU NPF NPT NPX NAD NXZ NZF NVG NEA NUV NUW NMI NIM NXP NXQ NXR NXC NXN NAC NAN NAZ NCA NKX NMY NMT NMS NNY NOM NPV NQP NRK NTC NUM NUO NXJ NXK NVX NVC NCP NQC NUC NCL NPC NCO NZH NKL NRB NNP NVN NXM NQJ NNJ NUJ NPY NVY NPG NQF NUF NXI NBJ NVJ NFM NZR NWI NPW NGO NGB NNB NTX NMP NFC NGK NFZ NXE NKR NBO NKO NMZ NEV NID NIQ NHA NMCO NDMO NEN NFL NQI NIF NPN NNF NNC NMB NAK NGX NZW NXG NOZ
MYD MYI MQY MQT MVF MVT MUI MUE MHD MUC MUJ MIY MPA MYN MHN MYJ MCA MZA MEN MFL MUS MNE MIW MUA MUH MFT BFK BLE BYM BBK BKN BFO BTA BTT BBF BFZ BJZ BFY BSE BNY BQH BNJ BLJ BHV BZM BKK BMT BPK BIE BAF BPS BSD MUN MPT MVS MIF
VKQ VMO VGM VCV VTN VBF VKI VKL VPV VTJ IIM IQI IQT IMT IQM IQN IMS IMC OIA VMV VIM VOQ VTF VOT VPQ VNV VVR VCI IQC IMI ICS
EVN EIM EVM ENX EVJ EVO EVP EMI EIO EIP EMJ CEV EVY EIV MAB ETX EOT FEV EIA EIN MMV
PMF PML PMX PCQ PCK PZC PNF PNI PYN DMF LEO DSM DMB KTF KSM KMM FMN FPT PMM PMO PMH PGM PMN PYM MFM CXE CMU CXH MFV SBI MMU MHF MNP MTT AFB AKP AYN VFL VMM VCF AFL NBH NBW MAV MHI MHE RMM RMI RFMZ RFM RMMZ MZF MSY APX MUO VTA SBG TFA MGB MBK CCA CFX CXA AMU BPF DTF MNB""".split()
out={}
for t in dict.fromkeys(T):
    try:
        k=yf.Ticker(t); h=k.history(start="1990-01-01",end="2022-01-01",auto_adjust=False,actions=True); m=k.history_metadata or {}
        out[t]=dict(n=len(h),first=str(h.index.min())[:10] if len(h) else None,last=str(h.index.max())[:10] if len(h) else None,name=m.get("longName") or m.get("shortName"),type=m.get("instrumentType"),exch=m.get("exchangeName"),px_med=float(h.Close.median()) if len(h) else None)
        if len(h): h.to_parquet(f"/tmp/calx/b/{t}.parquet")
    except Exception as e: out[t]=dict(n=-1,err=str(e)[:80])
    time.sleep(.15)
json.dump(out,open("/tmp/calx/b/probe.json","w"),indent=0)

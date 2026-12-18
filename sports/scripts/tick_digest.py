"""One-call digest for the fund cron tick (replaces ~6-10 tool calls per tick; peer token audit 12-07).

Prints NOCHANGE on the first line when nothing needs the lead or the user; otherwise CHANGED: <items>, then the digest.
Read-only except its own state file (~/.claude/quant-sports/state/tick_digest.json). Never places orders, never edits .env.
Flags: KILL/LEAD_KILL files, orig7 live P&L at/below a revert line, new cohort_kill / loss_stop rows, new losing live settles
(kalshi_exec, lead_exec, exp_exec), SSL/DNS or non-transient errors (or >= 3 transient) in 8 h, new non-routine venue mail,
unmerged findings_inbox rows, LLM1/LLM1b verdict not PENDING, MC1 judge due (>= 7 valid dates), usage >= 85%, cron renewal.
Run: python3 sports/scripts/tick_digest.py [--no-mail] [--dry] (--dry = do not save state).
Headless (launchd, fund_tick_headless.sh; FUND_TICK_HEADLESS=1): no cron-renewal flag; usage and unmerged inbox rows are
info lines only; an unreadable findings inbox (~/Desktop is TCC-blocked for launchd) is an info line, not a silent zero.
"""
import datetime as dt
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

H = Path.home()
K = H / ".claude/quant-kalshi"
QS = H / ".claude/quant-sports"
REPO = Path(os.environ.get("FUND_REPO") or Path(__file__).resolve().parents[1])   # deployed copy: FUND_REPO = repo sports/
HEADLESS = os.environ.get("FUND_TICK_HEADLESS") == "1"
STATE = QS / "state/tick_digest.json"
TRANSIENT = ("header_timestamp_expired", "ConnectionError", "ConnectTimeout", "ReadTimeout")
ROUTINE_MAIL = ("Traders' Insight", "Traders Insight", "Markets settled", "Market Settled", "Sold ", "Bought ",
                "Market Paid Out", "Order Filled", "Think Before You Click", "Webinars", "Upcoming Events", "up next")
NEWSLETTER_FROM = "noresponse@email.in"   # IBKR marketing sender (truncated in gmailx output): flag only on IMPORTANT words
IMPORTANT = ("rule", "settle", "resolution", "resolve", "source", "change", "restrict", "deposit", "withdraw", "account",
             "terms", "notice", "specification", "action required", "verify", "suspend", "close")
SMALL_LOSS = -3.0        # lead_exec / exp_exec ($2-5 measurement and lead bets): only flag losses at or below this
CRON_RENEW_DAYS = 6


def jl(p):
    try:
        return [json.loads(l) for l in open(p) if l.strip()]
    except FileNotFoundError:
        return []


def sh(cmd, timeout=120):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout).stdout
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {timeout}s: {cmd[:60]}"


def main():
    args = set(sys.argv[1:])
    now = dt.datetime.now(dt.timezone.utc)
    prev = json.loads(STATE.read_text()) if STATE.exists() else {}
    since = prev.get("ts") or (now - dt.timedelta(hours=8)).isoformat()
    flags, info = [], []

    st = sh(f"cd {K} && .venv/bin/python scripts/kalshi_exec.py status 2>&1", 75).splitlines()
    info += [l.rstrip() for l in st[5:8] if l.strip()]

    kills = [p for p in ("KILL", "data/KILL", "LEAD_KILL", "data/LEAD_KILL") if (K / p).exists()]
    if kills:
        flags.append(f"KILL files present: {kills} (removal is the user's)")

    rows = jl(K / "data/kalshi_exec.jsonl")
    coh = {r["ticker"]: r.get("cohort") for r in rows if r.get("event") == "order" and r.get("mode") == "live"}
    live_settles = [r for r in rows if r.get("event") == "settle" and r.get("mode") == "live"]
    o7 = [float(r.get("pnl") or 0) for r in live_settles if coh.get(r.get("ticker")) == "orig7"]
    o7_pnl = round(sum(o7), 2)
    info.append(f"orig7 live {len(o7)} settled / ${o7_pnl:+.2f}")
    for f in ("step3.json", "step3b.json"):
        try:
            s = json.loads((K / "data" / f).read_text())
            line = round(s["orig7_live_pnl_at_step"] - s["revert_if_orig7_loss_usd"], 2)
            info.append(f"  revert line {f}: {line:+.2f}")
            if o7_pnl <= line:
                flags.append(f"orig7 ${o7_pnl:+.2f} <= {f} revert line {line:+.2f} (revert is the user's: backup in {f})")
        except (FileNotFoundError, KeyError, ValueError) as e:
            flags.append(f"cannot read {f}: {e}")
    for ev in ("cohort_kill", "loss_stop"):
        new = [r for r in rows if r.get("event") == ev and r.get("ts", "") > since]
        if new:
            flags.append(f"new {ev}: " + "; ".join(f"{r.get('cohort', '')} {r.get('reason', r.get('day', ''))}" for r in new))

    # new live settles in every journal the scoreboard reads
    new_set = []
    for name in ("kalshi_exec", "lead_exec", "exp_exec"):
        for r in jl(K / f"data/{name}.jsonl"):
            if r.get("event") == "settle" and r.get("mode", "live") == "live" and (r.get("ts") or "") > since:
                new_set.append((name, r.get("ticker", "")[-24:], coh.get(r.get("ticker")) or r.get("strategy") or "",
                                round(float(r.get("pnl") or 0), 2)))
    if new_set:
        info.append(f"new live settles since {since[:16]}Z: {len(new_set)}, net ${sum(x[3] for x in new_set):+.2f}")
        losers = [x for x in new_set if x[3] < 0 and (x[0] == "kalshi_exec" or x[3] <= SMALL_LOSS)]
        if losers:
            flags.append("losing settles: " + "; ".join(f"{a}:{c} {b} {d:+.2f}" for a, b, c, d in losers))

    cut = (now - dt.timedelta(hours=8)).isoformat()
    for name in ("kalshi_exec", "lead_exec"):
        errs = [r for r in jl(K / f"data/{name}.jsonl") if r.get("event") == "error" and r.get("ts", "") >= cut]
        bad = [r for r in errs if not any(t in (r.get("error") or "") for t in TRANSIENT)]
        if bad or len(errs) >= 3:
            ssl = any("SSL" in (r.get("error") or "") or "CERTIFICATE" in (r.get("error") or "") for r in errs)
            flags.append(f"{name}: {len(errs)} errors in 8 h ({len(bad)} non-transient)"
                         + (" SSL -> check /etc/resolver/kalshi.com + dig +short api.elections.kalshi.com" if ssl else "")
                         + ": " + "; ".join(sorted({(r.get('error') or '')[:70] for r in errs})))
        elif errs:
            info.append(f"{name}: {len(errs)} transient error(s) in 8 h (ignored)")

    seen_mail = set(prev.get("mail", []))
    mail_now, gmail_expired = [], bool(prev.get("gmail_expired"))
    if "--no-mail" not in args:
        out = sh("gmailx search all 'from:(kalshi.com OR interactivebrokers.com OR forecastex.com) newer_than:1d' -n 25 2>&1", 60)
        gmail_expired = "invalid_grant" in out or ("expired" in out.lower() and "token" in out.lower())
        if gmail_expired and not prev.get("gmail_expired"):
            flags.append("gmailx token expired -> user re-login (flagged once; info line until it clears)")
        elif gmail_expired:
            info.append("gmailx token still expired (user queue F3) -> venue mail unread")
        mail_now = [l.strip() for l in out.splitlines() if l.startswith("*") and not any(k in l for k in ROUTINE_MAIL)
                    and not (NEWSLETTER_FROM in l and not any(w in l.lower() for w in IMPORTANT))]
        fresh = [m for m in mail_now if m not in seen_mail]
        if fresh:
            flags.append("new venue mail: " + " || ".join(m[:150] for m in fresh))

    try:
        inbox = [json.loads(l) for l in open(REPO / "notes/findings_inbox.jsonl") if l.strip()]
        last = max([i for i, r in enumerate(inbox) if r.get("kind") == "merged"], default=-1)
        if len(inbox) - last - 1 > 0:
            # headless: agents report to the lead session, which merges; a mid-run agent row must not wake claude -p
            (info if HEADLESS else flags).append(f"{len(inbox) - last - 1} unmerged findings_inbox rows")
    except (FileNotFoundError, PermissionError) as e:
        info.append(f"findings inbox not readable here ({type(e).__name__}; launchd cannot read ~/Desktop) -> lead merges")

    sc = sorted(glob.glob(str(QS / "results/llm1/score_2*.json")))
    if sc:
        d = json.loads(Path(sc[-1]).read_text())
        info.append(f"LLM1 {Path(sc[-1]).name}: {d.get('verdict')} ({d.get('verdict_reason')}); 1b {d.get('llm1b_verdict')} "
                    f"({d.get('llm1b_reason')})")
        for k in ("verdict", "llm1b_verdict"):
            if d.get(k) not in (None, "PENDING") and d.get(k) != prev.get(k):
                flags.append(f"LLM1 {k} = {d.get(k)}: {d.get('verdict_reason' if k == 'verdict' else 'llm1b_reason')}")
        cur_llm = {k: d.get(k) for k in ("verdict", "llm1b_verdict")}
    else:
        cur_llm = {}

    mc = [r for r in jl(QS / "data/mc1/daily.jsonl") if r.get("n_flags") is not None]
    info.append(f"MC1 valid dates {len(mc)}; last {mc[-1]['date']} n_flags {mc[-1]['n_flags']}" if mc else "MC1 no rows")
    if len(mc) >= 7 and not prev.get("mc1_judge_flagged"):
        flags.append(f"MC1 judge due: {len(mc)} valid dates, n_flags {[r['n_flags'] for r in mc]} "
                     "(prereg: median over 7 valid dates; >= 15 success, < 5 kill)")

    xp = QS / "state/exp_export_last"
    if xp.exists():
        info.append("KFG1 " + xp.read_text().strip().split(": ", 1)[-1][:120])

    try:
        u = json.loads((H / ".claude/usage-watch/state.json").read_text()).get("percent")
        info.append(f"usage {u}% weekly")
        if u is not None and u >= 85 and not HEADLESS:
            flags.append(f"usage {u}% >= 85%")
    except (FileNotFoundError, ValueError):
        pass

    cron_created = prev.get("cron_created") or now.date().isoformat()
    if not HEADLESS and (now.date() - dt.date.fromisoformat(cron_created)).days >= CRON_RENEW_DAYS:
        flags.append(f"cron created {cron_created}: re-create the fund tick (7-day expiry), then run with --cron-renewed")
    if "--cron-renewed" in args:
        cron_created = now.date().isoformat()

    print("CHANGED: " + " | ".join(flags) if flags else "NOCHANGE")
    print(f"{now.isoformat(timespec='minutes')} since {since[:16]}")
    print("\n".join(info))
    if "--dry" not in args:
        STATE.write_text(json.dumps({"ts": now.isoformat(), "mail": sorted(set(mail_now) | seen_mail)[-200:],
                                     "mc1_judge_flagged": prev.get("mc1_judge_flagged") or len(mc) >= 7,
                                     "cron_created": cron_created, "gmail_expired": gmail_expired, **cur_llm}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

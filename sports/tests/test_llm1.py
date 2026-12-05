"""Offline tests for LLM1 (scripts/llm1_forecast.py, llm1_log.py, llm1_score.py). No network, no LLM, $0."""
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import llm1_forecast as F  # noqa: E402
import llm1_log as L  # noqa: E402
import llm1_score as S  # noqa: E402

NOW = datetime(2026, 12, 4, 20, 0, tzinfo=timezone.utc)


def mk(ticker="KXFOO-26DEC10-T1", days=5.0, ya="0.30", yb="0.25", v24="0", oi="100", status="active", **kw):
    m = {"ticker": ticker, "status": status, "market_type": "binary",
         "close_time": (NOW + timedelta(days=days)).isoformat().replace("+00:00", "Z"),
         "yes_ask_dollars": ya, "yes_bid_dollars": yb,
         "no_ask_dollars": f"{1 - float(yb):.4f}", "no_bid_dollars": f"{1 - float(ya):.4f}",
         "volume_24h_fp": v24, "open_interest_fp": oi, "volume_fp": "10", "title": "Foo above 1?",
         "rules_primary": "If foo is above 1 on Dec 10, 2026, then the market resolves to Yes.",
         "rules_secondary": "Source: the Foo Bureau.", "yes_sub_title": "Above 1"}
    m.update(kw)
    return m


def ev(cat="Economics", series="KXFOO", markets=None, et="KXFOO-26DEC10"):
    return {"event_ticker": et, "series_ticker": series, "category": cat, "title": "Foo in December",
            "markets": markets if markets is not None else [mk()]}


# ------------------------------------------------------------------ universe (notes/llm1.md section 1)
def test_qualify_thin_economics_market():
    assert L.qualify(ev(), mk(), NOW) == (True, "ok")


@pytest.mark.parametrize("kw,reason", [
    ({"v24": "101"}, "not_thin"), ({"oi": "5001"}, "not_thin"), ({"ya": "0.50", "yb": "0.29"}, "spread"),
    ({"yb": "0.00"}, "one_sided"), ({"ya": "1.00"}, "one_sided"), ({"days": 0.9}, "horizon"), ({"days": 21.5}, "horizon"),
    ({"status": "closed"}, "not_active_binary"),
])
def test_qualify_rejects(kw, reason):
    assert L.qualify(ev(), mk(**kw), NOW) == (False, reason)


def test_qualify_boundaries_inclusive():
    assert L.qualify(ev(), mk(v24="100", oi="5000", ya="0.45", yb="0.25"), NOW)[0]      # spread exactly 0.20
    assert L.qualify(ev(), mk(days=1.0001), NOW)[0] and L.qualify(ev(), mk(days=20.999), NOW)[0]


@pytest.mark.parametrize("cat,series,ok", [
    ("Sports", "KXNBA", False), ("Climate and Weather", "KXRAIN", False), ("Crypto", "KXBTC15M", False),
    ("Economics", "KXHIGHNY", False), ("Financials", "KX10YRRATEEVENT", False), ("Commodities", "KXGOLDD", False),
    ("Financials", "KXWENCC", True), ("Entertainment", "KXRT", True), ("Politics", "KXEOWEEK", True),
])
def test_qualify_categories_and_price_series(cat, series, ok):
    assert L.qualify(ev(cat=cat, series=series), mk(ticker=f"{series}-26DEC10-T1"), NOW)[0] is ok


def test_include_price_series_flag():
    e = ev(cat="Financials", series="KXGOLDEVENT")
    assert not L.qualify(e, mk(), NOW)[0]
    assert L.qualify(e, mk(), NOW, include_price_series=True)[0]


def test_scan_groups_by_event_and_counts_reasons():
    e1 = ev(markets=[mk("A-1"), mk("A-2", v24="500")], et="A")
    e2 = ev(cat="Sports", markets=[mk("B-1")], et="B")
    found, reasons = L.scan([e1, e2], NOW)
    assert list(found) == ["A"] and [m["ticker"] for m in found["A"][1]] == ["A-1"]
    assert reasons == {"ok": 1, "not_thin": 1, "category:Sports": 1}


# ------------------------------------------------------------------ fee + paper bet (prereg)
def test_fee_matches_kalshi_rounding():
    assert L.fee_total(10, 0.50) == 0.18          # 0.175 -> ceil to the cent
    assert L.fee_total(10, 0.04) == 0.03          # 0.02688 -> 0.03
    assert L.fee_total(1, 0.50) == 0.02
    assert L.fee_total(0, 0.5) == 0.0
    assert L.fee_total(10, 0.50, mult=0.5) == 0.09   # 0.0875


def test_paper_bet_yes_no_and_threshold():
    b = L.paper_bet(0.14, 0.04, 0.97)
    assert b["side"] == "yes" and b["contracts"] == 10 and b["fee"] == 0.03 and b["stake"] == pytest.approx(0.43)
    assert L.paper_bet(0.07, 0.04, 0.97) is None                 # edge .03 < fee/10 + .05
    nb = L.paper_bet(0.20, 0.25, 0.70)                          # NO: 0.80 - 0.70 = .10 >= .015 + .05
    assert nb["side"] == "no" and nb["price"] == 0.70
    # exactly at the bar: ask 0.50 -> fee 0.18/10 = 0.018; bar = 0.068
    assert L.paper_bet(0.568, 0.50, 0.55) is not None
    assert L.paper_bet(0.567, 0.50, 0.55) is None
    assert L.paper_bet(None, 0.5, 0.5) is None
    assert L.paper_bet(0.9, float("nan"), 0.2) is None           # no YES ask, NO side has no edge


def test_mid_rule_never_bets_inside_the_spread():
    for ya, yb in [(0.30, 0.25), (0.04, 0.02), (0.97, 0.80)]:
        mid = (ya + yb) / 2
        assert L.paper_bet(mid, ya, 1 - yb) is None


# ------------------------------------------------------------------ prompt / parse / aggregate
def evin(n=3):
    return F.EventIn.from_api({"event_ticker": "KXFOO-26DEC10", "title": "Foo in December", "category": "Economics",
                               "settlement_sources": [{"name": "Foo Bureau", "url": "x"}]},
                              [mk(f"KXFOO-26DEC10-T{i}", yes_sub_title=f"Above {i}") for i in range(n)])


def test_prompt_lists_every_contract_rules_and_no_price():
    p = F.build_event_prompt(evin(), "headline A", NOW)
    for i in range(3):
        assert f"[{i + 1}] KXFOO-26DEC10-T{i}" in p
    assert "If foo is above 1" in p and "Fine print common to all contracts: Source: the Foo Bureau." in p
    assert "0.30" not in p and "0.25" not in p and "bid" not in p.lower()   # the market price is withheld
    assert "Now is 2026-12-04 20:00 UTC" in p and "FORMAT: KALSHI_EVENT" in p


def test_parse_event_answer_formats():
    t = ["KX-A", "KX-B", "KX-C", "KX-D"]
    txt = "KX-A: 10%\n**KX-B**: 35.5%\n- KX-C = 99 %\nKX-A: 12%\nKX-D: 150%\n"
    assert F.parse_event_answer(txt, t) == {"KX-A": 0.12, "KX-B": 0.355, "KX-C": 0.99}   # last wins; 150% dropped
    assert F.parse_event_answer("KX-AB: 40%", ["KX-A"]) == {}                            # no prefix match


def test_forecaster_median_clip_and_min_valid():
    answers = ["KXFOO-26DEC10-T0: 1%\nKXFOO-26DEC10-T1: 40%", "KXFOO-26DEC10-T0: 0%\nKXFOO-26DEC10-T1: 50%",
               "KXFOO-26DEC10-T0: 3%\nKXFOO-26DEC10-T1: 90%\nKXFOO-26DEC10-T2: 70%"]
    llm = F.MockLLM("m", responder=answers)
    fc = F.EventForecaster([llm], n_samples=3, use_news=False, use_tools=False, min_valid=2).forecast(evin(), as_of=NOW)
    assert fc.raw_median["KXFOO-26DEC10-T0"] == 0.01 and fc.probs["KXFOO-26DEC10-T0"] == 0.02     # clip [.02, .98]
    assert fc.probs["KXFOO-26DEC10-T1"] == 0.5
    assert "KXFOO-26DEC10-T2" not in fc.probs                                                    # 1 valid < 2
    assert fc.prompt_hash and fc.template_hash == F.TEMPLATE_HASH and fc.error is None


def test_forecaster_survives_llm_failures():
    llm = F.MockLLM("m", responder=F.mock_event_answer, fail_on={0, 1, 2})
    fc = F.EventForecaster([llm], n_samples=3, use_news=False, use_tools=False).forecast(evin(), as_of=NOW)
    assert fc.probs == {} and "no market reached" in fc.error


# ------------------------------------------------------------------ news: date cap + PM block
RSS = """<?xml version="1.0"?><rss><channel>
<item><title>Foo rises - Reuters</title><pubDate>Thu, 03 Dec 2026 10:00:00 GMT</pubDate><source url="x">Reuters</source></item>
<item><title>Foo rises - Reuters</title><pubDate>Thu, 03 Dec 2026 09:00:00 GMT</pubDate><source url="x">Reuters</source></item>
<item><title>Future foo</title><pubDate>Fri, 04 Dec 2026 21:00:00 GMT</pubDate><source url="x">AP</source></item>
<item><title>Kalshi traders price foo at 40%</title><pubDate>Thu, 03 Dec 2026 08:00:00 GMT</pubDate><source url="x">X</source></item>
<item><title>Undated foo</title><source url="x">Y</source></item>
<item><title>Old foo</title><pubDate>Mon, 01 Sep 2026 08:00:00 GMT</pubDate><source url="x">Z</source></item>
</channel></rss>"""


def test_news_is_date_capped_deduped_and_pm_blocked():
    txt, meta = F.google_news("foo", NOW, http_get=lambda url, params=None: RSS)
    assert meta["n_kept"] == 1 and meta["n_dropped_future"] == 1 and meta["n_undated"] == 1 and meta["n_blocked_pm"] == 1
    assert "Future foo" not in txt and "Kalshi" not in txt and "Old foo" not in txt
    assert datetime.fromisoformat(meta["max_pub"]) <= NOW
    assert "2026-12-03 10:00Z | Reuters | Foo rises" in txt


def test_news_query_strips_filler():
    assert F.news_query("How many Executive Orders will Trump sign this week?") == "Executive Orders Trump sign"


# ------------------------------------------------------------------ CLI provider (fake subprocess)
class _P:
    def __init__(self, out, rc=0):
        self.stdout, self.stderr, self.returncode = out, "", rc


def test_claude_cli_parses_cost_and_strips_tools():
    seen = {}

    def runner(cmd, **kw):
        seen["cmd"], seen["input"] = cmd, kw["input"]
        return _P(json.dumps({"is_error": False, "subtype": "success", "result": "KX-A: 40%", "total_cost_usd": 0.0123,
                              "usage": {"input_tokens": 5, "cache_creation_input_tokens": 600, "cache_read_input_tokens": 0,
                                        "output_tokens": 80, "server_tool_use": {"web_search_requests": 0}},
                              "modelUsage": {"claude-opus-5-5": {}}, "stop_reason": "end_turn"}))
    llm = F.ClaudeCLILLM("claude-opus-5-5", runner=runner)
    r = llm.complete("prompt text")
    assert r.cost_usd == 0.0123 and r.input_tokens == 605 and r.output_tokens == 80 and r.model == "claude-opus-5-5"
    c = seen["cmd"]
    assert c[c.index("--tools") + 1] == "" and "--strict-mcp-config" in c and "--no-session-persistence" in c
    assert c[c.index("--setting-sources") + 1] == "" and seen["input"] == "prompt text"
    web = F.ClaudeCLILLM("claude-sonnet-5-5", tools="WebSearch", runner=runner).command(None)
    assert web[web.index("--tools") + 1] == "WebSearch" and "--allowedTools" in web


def test_claude_cli_errors_raise():
    bad = F.ClaudeCLILLM("m", runner=lambda c, **k: _P(json.dumps({"is_error": True, "subtype": "error", "result": "x"})))
    with pytest.raises(F.LLMError):
        bad.complete("p")
    junk = F.ClaudeCLILLM("m", runner=lambda c, **k: _P("not json", rc=1))
    with pytest.raises(F.LLMError):
        junk.complete("p")

    def slow(c, **k):
        raise subprocess.TimeoutExpired(c, 1)
    with pytest.raises(F.LLMError):
        F.ClaudeCLILLM("m", runner=slow).complete("p")


# ------------------------------------------------------------------ logger rows
def _fc(probs, as_of=NOW, max_pub="2026-12-04T19:00:00+00:00"):
    fc = F.EventForecast(event_ticker="KXFOO-26DEC10", as_of=as_of, probs=probs, raw_median=probs,
                         samples=[{"probs": probs, "served": "claude-opus-5-5"}], cost_usd=0.12)
    fc.research_meta = {"news": {"n_kept": 3, "max_pub": max_pub, "n_dropped_future": 0}}
    return fc


def test_build_rows_uses_post_forecast_quote_and_falls_back_to_sighting_mid():
    e = ev(markets=[mk("T1"), mk("T2")])
    sight = {"T1": {"ts_sighted": "2026-12-04T19:55:00Z", **L.quote_of(mk("T1"))}}
    post = {"T1": L.quote_of(mk("T1", ya="0.20", yb="0.18")), "T2": L.quote_of(mk("T2", ya="0.99", yb="0.00"))}
    rows = L.build_rows("r", e, e["markets"], _fc({"T1": 0.40, "T2": 0.40}), sight, post, (1.0, None), ["m"], "v",
                        NOW + timedelta(minutes=2))
    r1, r2 = rows
    assert r1["mid"] == 0.19 and r1["mid_source"] == "post_forecast" and r1["bet"]["side"] == "yes"
    assert r1["bet"]["price"] == 0.20 and r1["ts_sighted"] == "2026-12-04T19:55:00Z"
    assert r2["mid"] == 0.275 and r2["mid_source"] == "sighting"          # post quote one-sided -> sighting mid
    assert r1["cost_alloc_usd"] == 0.06 and r1["lookahead_ok"] is True and r1["bet_mid_rule"] is None


def test_build_rows_blocks_bet_on_lookahead():
    e = ev(markets=[mk("T1")])
    rows = L.build_rows("r", e, e["markets"], _fc({"T1": 0.9}, max_pub="2026-12-04T21:00:00+00:00"), {},
                        {"T1": L.quote_of(mk("T1"))}, (1.0, None), ["m"], "v", NOW)
    assert rows[0]["lookahead_ok"] is False and rows[0]["bet"] is None


def test_spend_by_day_and_dedupe():
    rows = [{"kind": "event_cost", "ts": "2026-12-04T01:00:00Z", "cost_usd": 0.1},
            {"kind": "event_cost", "ts": "2026-12-04T05:00:00Z", "cost_usd": 0.2},
            {"kind": "event_cost", "ts": "2026-12-05T01:00:00Z", "cost_usd": 0.3},
            {"kind": "forecast", "ticker": "A", "n": 1}, {"kind": "forecast", "ticker": "A", "n": 2}]
    assert L.spend_by_day(rows) == {"2026-12-04": pytest.approx(0.3), "2026-12-05": 0.3}
    assert L.forecast_tickers(rows) == {"A"} and S.forecast_rows(rows) == [{"kind": "forecast", "ticker": "A", "n": 1}]


def test_real_run_refuses_without_daily_cap(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(L, "RESULTS", tmp_path)
    assert L.main(["run"]) == 2
    assert "needs --daily-cap-usd" in capsys.readouterr().out


# ------------------------------------------------------------------ scorer
def test_bet_pnl():
    b = {"side": "yes", "price": 0.04, "contracts": 10, "fee": 0.03}
    assert S.bet_pnl(b, 1) == (pytest.approx(10 - 0.43), pytest.approx(0.43))
    assert S.bet_pnl(b, 0) == (pytest.approx(-0.43), pytest.approx(0.43))
    n = {"side": "no", "price": 0.70, "contracts": 10, "fee": 0.15}
    assert S.bet_pnl(n, 0)[0] == pytest.approx(10 - 7.15)


def test_cluster_boot_resamples_whole_events():
    # 20 events x 10 identical rows: clustered CI must equal the CI of 20 event means, wider than iid on 200 rows
    rng = np.random.default_rng(0)
    ev_vals = rng.normal(0, 1, 20)
    g = np.repeat(np.arange(20), 10)
    x = np.repeat(ev_vals, 10)
    cb = S.cluster_boot(g, x, np.ones_like(x), B=4000)
    iid = S.cluster_boot(np.arange(200), x, np.ones_like(x), B=4000)
    assert cb["n_clusters"] == 20 and cb["n"] == 200 and cb["point"] == pytest.approx(ev_vals.mean())
    assert (cb["hi"] - cb["lo"]) > 2 * (iid["hi"] - iid["lo"])
    assert S.cluster_boot(np.array([]), np.array([]), np.array([]))["point"] is None


@pytest.mark.parametrize("n,lo,hi,bpt,bhi,exp", [
    (149, 0.10, 0.20, -0.008, -0.005, "PENDING"),
    (150, -0.30, -0.01, -0.008, -0.005, "DEAD"),       # P&L CI upper < 0
    (150, 0.01, 0.20, 0.004, 0.010, "DEAD"),           # model Brier worse than mid (point estimate)
    (150, 0.01, 0.20, -0.006, -0.001, "PASS"),
    (150, -0.05, 0.20, -0.006, -0.001, "CONTINUE"),
    (150, 0.01, 0.20, -0.004, 0.002, "CONTINUE"),      # Brier CI crosses 0 -> not yet a pass
    (300, -0.05, 0.20, -0.006, -0.001, "DEAD"),        # not distinguishable at 300
    (300, 0.01, 0.20, -0.006, -0.001, "PASS"),
])
def test_verdict_follows_prereg(n, lo, hi, bpt, bhi, exp):
    assert S.verdict(n, {"lo": lo, "hi": hi}, {"point": bpt, "hi": bhi})[0] == exp


def _row(t, e, p, mid, bet=None, qp=None):
    return {"kind": "forecast", "ticker": t, "event_ticker": e, "p_model": p, "mid": mid, "bet": bet,
            "bet_mid_rule": None, "quote_post": qp or {"status": "active", "yes_ask": mid + 0.02, "no_ask": 1 - mid + 0.02},
            "fee_multiplier": 1.0, "ts_forecast": "2026-12-04T20:00:00Z", "close_time": "2026-12-10T20:00:00Z",
            "news_max_pub": "2026-12-04T19:00:00+00:00", "lookahead_ok": True}


def test_score_end_to_end_synthetic():
    rows, settle = [], {}
    rng = np.random.default_rng(3)
    for i in range(60):
        y = int(rng.random() < 0.3)
        mid = 0.3
        p = 0.6 if y else 0.1                             # an oracle-ish model: must beat the mid in Brier
        bet = L.paper_bet(p, mid + 0.02, 1 - mid + 0.02)
        rows.append(_row(f"T{i}", f"E{i // 3}", p, mid, bet))
        settle[f"T{i}"] = {"result": "yes" if y else "no"}
    rows.append(_row("V", "EV", 0.5, 0.5))
    settle["V"] = {"result": "scalar", "void": True}
    res = S.score(rows, settle)
    assert res["counts"]["settled"] == 60 and res["counts"]["void_or_scalar"] == 1
    b = res["paired_brier_model_minus_mid"]
    assert b["point"] < 0 and b["hi"] < 0 and b["n_clusters"] == 20
    r = res["paper_pnl_per_dollar"]
    assert r["n"] == 60 and r["point"] > 0
    assert res["verdict"] == "PENDING"                    # 60 < 150
    assert "placebo_rule_pnl_per_dollar" in res["secondary_not_verdict"]
    assert res["baseline_mid_rule"]["n_bets"] == 0


def test_lookahead_checks_flag_bad_rows():
    good = _row("A", "E", 0.5, 0.5)
    bad = dict(_row("B", "E", 0.5, 0.5), news_max_pub="2026-12-05T00:00:00+00:00", close_time="2026-12-04T10:00:00Z")
    msgs = S.lookahead_checks([good, bad])
    assert any("news after forecast: B" in m for m in msgs) and any("forecast after close: B" in m for m in msgs)
    assert not any(": A" in m for m in msgs)


def test_amendment_alpha_and_llm1b_verdict():
    import numpy as np
    import llm1_score as S
    g = np.repeat(np.arange(40), 2); num = np.linspace(-1, 1, 80); den = np.ones(80)
    a95, a975 = S.cluster_boot(g, num, den, B=2000), S.cluster_boot(g, num, den, B=2000, alpha=S.ALPHA)
    assert a975["level"] == 0.975 and a975["lo"] <= a95["lo"] and a975["hi"] >= a95["hi"]
    assert S.verdict_1b(299, {"lo": -0.02, "hi": -0.01})[0] == "PENDING"
    assert S.verdict_1b(300, {"lo": -0.02, "hi": -0.01})[0] == "PASS"
    assert S.verdict_1b(300, {"lo": -0.02, "hi": 0.001})[0] == "DEAD"

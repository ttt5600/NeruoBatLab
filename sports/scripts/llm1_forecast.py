"""LLM1 forecaster: one Kalshi event (its qualifying markets) -> one probability per market. Reuses mbot.

Pre-registration: sports/notes/prereg_LLM1_thin_markets.md. Builder notes: sports/notes/llm1.md.

What is reused from sports/metaculus_bot (package mbot, unchanged):
  * the LLM providers (`mbot.llm.build_llm`: anthropic / openrouter / openai / metaculus, plus MockLLM for tests) and
    their cost accounting (`mbot.llm.cost_usd`, list prices);
  * the free official-data research tools (`mbot.tools.default_tools`: FRED, BLS, BEA, Federal Register, AAA gas,
    TSA, OpenRouter, NOAA, NWS) matched on the market text through an mbot `Question`;
  * the aggregation and calibration guards (`mbot.aggregate`: median of N independent samples, clip [0.02, 0.98],
    extremizing off), and the system prompt (`mbot.prompts.SYSTEM`).

What is new here:
  * `ClaudeCLILLM` ("claudecli:<model>"): Claude through the local `claude -p` CLI (the user's Claude subscription;
    no API key exists on this machine as of 2026-12-04). It reports the API-list-price cost of every call
    (`total_cost_usd`), which is what we log and cap; whether real dollars move depends on the subscription.
  * `google_news`: free Google News RSS headlines, DATE-CAPPED: an item is kept only if its pubDate <= as_of (the
    forecast timestamp) -- in forward mode nothing later can exist, the filter guards a re-run / backtest misuse.
  * an EVENT-level prompt: every qualifying market of one event in one call, one "TICKER: NN%" line each, so ladder
    strikes stay coherent and cost scales with events, not strikes.
  * the market price is NOT shown to the model (independent forecast; see notes/llm1.md section 3).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Callable

MBOT_DIR = Path(__file__).resolve().parents[1] / "metaculus_bot"
if str(MBOT_DIR) not in sys.path:
    sys.path.insert(0, str(MBOT_DIR))

from mbot import aggregate as agg  # noqa: E402
from mbot.llm import (BaseLLM, LLMError, LLMRefusal, LLMResponse, MockLLM, build_llm, cost_usd,  # noqa: E402
                      estimate_tokens)
from mbot.prompts import SYSTEM  # noqa: E402
from mbot.questions import Question  # noqa: E402
from mbot.tools import default_tools, run_tools  # noqa: E402

PROMPT_VERSION = "llm1-event-v1"
CLIP_LO, CLIP_HI = 0.02, 0.98          # mbot binary defaults (MBOT_BINARY_CLIP_LO/HI)
USER_AGENT = "quant-sports-readonly-llm1 (personal research; forward paper only)"


# ---------------------------------------------------------------------------------------------------------------
# LLM provider: the local Claude Code CLI
# ---------------------------------------------------------------------------------------------------------------
class ClaudeCLILLM(BaseLLM):
    """`claude -p` with every extra stripped: own system prompt, no tools (or only WebSearch for the research brief),
    no MCP servers, no settings / CLAUDE.md, no session file. Measured overhead 2026-12-04: ~640 input tokens/call."""

    provider = "claudecli"

    def __init__(self, model: str, effort: str | None = "medium", tools: str = "", timeout: float = 900.0,
                 max_budget_usd: float = 1.50, claude_bin: str | None = None, runner: Callable | None = None,
                 max_tokens: int = 16000):
        super().__init__(model, max_tokens=max_tokens, effort=effort)
        self.tools = tools
        self.timeout = timeout
        self.max_budget_usd = max_budget_usd
        self.claude_bin = claude_bin or os.environ.get("LLM1_CLAUDE_BIN", "claude")
        self._run = runner or subprocess.run

    def worst_case_cost(self, prompt: str) -> float:
        return cost_usd("anthropic", self.model, estimate_tokens(prompt) + 700, self.max_tokens)

    def command(self, system: str | None) -> list[str]:
        cmd = [self.claude_bin, "-p", "--model", self.model, "--output-format", "json", "--no-session-persistence",
               "--system-prompt", system or SYSTEM, "--strict-mcp-config", "--setting-sources", "",
               "--disable-slash-commands", "--max-budget-usd", f"{self.max_budget_usd:.2f}"]
        if self.effort:
            cmd += ["--effort", self.effort]
        if self.tools:
            cmd += ["--tools", self.tools, "--allowedTools", self.tools]
        else:
            cmd += ["--tools", ""]
        return cmd

    def complete(self, prompt: str, system: str | None = None) -> LLMResponse:
        with tempfile.TemporaryDirectory(prefix="llm1_") as tmp:      # empty cwd: no project files in context
            try:
                p = self._run(self.command(system), input=prompt, capture_output=True, text=True,
                              timeout=self.timeout, cwd=tmp)
            except subprocess.TimeoutExpired as e:
                raise LLMError(f"claude CLI timeout after {self.timeout}s") from e
        out = (p.stdout or "").strip()
        try:
            j = json.loads(out.splitlines()[-1] if out else "{}")
        except json.JSONDecodeError as e:
            raise LLMError(f"claude CLI non-JSON output (rc {p.returncode}): {out[:200]} {(p.stderr or '')[:200]}") from e
        if j.get("is_error") or j.get("subtype") not in (None, "success"):
            raise LLMError(f"claude CLI error: {j.get('subtype')} {str(j.get('result'))[:200]}")
        if j.get("stop_reason") == "refusal":
            raise LLMRefusal("refusal")
        u = j.get("usage") or {}
        tin = int(u.get("input_tokens") or 0) + int(u.get("cache_read_input_tokens") or 0) + \
            int(u.get("cache_creation_input_tokens") or 0)
        tout = int(u.get("output_tokens") or 0)
        served = ",".join(sorted((j.get("modelUsage") or {}).keys())) or self.model
        srv = u.get("server_tool_use") or {}
        return LLMResponse(text=str(j.get("result") or ""), model=served, provider=self.provider, input_tokens=tin,
                           output_tokens=tout, cost_usd=float(j.get("total_cost_usd") or 0.0),
                           stop_reason=j.get("stop_reason"),
                           extra={"web_search_requests": int(srv.get("web_search_requests") or 0),
                                  "duration_ms": j.get("duration_ms"), "session_id": j.get("session_id")})


def build(entry: str, effort: str | None = "medium", tools: str = "") -> BaseLLM:
    """'claudecli:<model>' -> ClaudeCLILLM; anything else -> mbot.llm.build_llm (needs that provider's API key)."""
    prov, _, model = entry.partition(":")
    if prov.strip().lower() == "claudecli":
        return ClaudeCLILLM(model.strip(), effort=effort, tools=tools)
    return build_llm(entry, effort=effort)


def build_ensemble(spec: str, effort: str | None = "medium") -> list[BaseLLM]:
    return [build(e.strip(), effort=effort) for e in spec.split(",") if e.strip()]


_CLI_VERSION: str | None = None


def cli_version() -> str:
    global _CLI_VERSION
    if _CLI_VERSION is None:
        try:
            _CLI_VERSION = subprocess.run([os.environ.get("LLM1_CLAUDE_BIN", "claude"), "--version"], capture_output=True,
                                          text=True, timeout=30).stdout.strip()[:60]
        except Exception:  # noqa: BLE001
            _CLI_VERSION = "unknown"
    return _CLI_VERSION


# ---------------------------------------------------------------------------------------------------------------
# Research: Google News RSS (date-capped) + mbot official-data tools
# ---------------------------------------------------------------------------------------------------------------
def _http_get_text(url: str, params: dict | None = None, timeout: float = 30.0) -> str:
    import requests
    r = requests.get(url, params=params, timeout=timeout, headers={"User-Agent": USER_AGENT})
    r.raise_for_status()
    return r.text


def news_query(title: str, max_words: int = 12) -> str:
    t = re.sub(r"[\"'?:()\[\]·|]+", " ", title)
    t = re.sub(r"\b(will|the|be|in|on|of|a|an|this|week|how|many|what|which)\b", " ", t, flags=re.I)
    words = [w for w in t.split() if w]
    return " ".join(words[:max_words])


def parse_rss(xml_text: str) -> list[dict]:
    items = []
    root = ET.fromstring(xml_text)
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        src_el = it.find("source")
        src = (src_el.text or "").strip() if src_el is not None and src_el.text else ""
        pd_raw = it.findtext("pubDate") or ""
        try:
            pub = parsedate_to_datetime(pd_raw)
            if pub.tzinfo is None:
                pub = pub.replace(tzinfo=timezone.utc)
            pub = pub.astimezone(timezone.utc)
        except (TypeError, ValueError):
            pub = None
        items.append({"title": title, "source": src, "pub": pub})
    return items


# prediction-market pages are blocked from retrieval: a model shown a market price copies it (ml_prior_art.md takeaway 2;
# AIA Forecaster arXiv 2511.07678 blocked these domains too)
PM_BLOCK = re.compile(r"kalshi|polymarket|predictit|manifold|metaculus|prediction market|betting odds|\bodds\b|"
                      r"sportsbook|oddschecker|covers\.com", re.I)


def filter_news(items: list[dict], as_of: datetime, lookback_days: int = 30, n: int = 12) -> tuple[list[dict], dict]:
    """Keep items published in [as_of - lookback, as_of]; undated items are dropped (cannot be shown to precede as_of);
    items from or about prediction markets / odds are dropped (no price leaks into the prompt)."""
    lo = as_of - timedelta(days=lookback_days)
    future = [i for i in items if i["pub"] is not None and i["pub"] > as_of]
    undated = [i for i in items if i["pub"] is None]
    blocked = [i for i in items if PM_BLOCK.search(f"{i['title']} {i['source']}")]
    items = [i for i in items if not PM_BLOCK.search(f"{i['title']} {i['source']}")]
    keep = [i for i in items if i["pub"] is not None and lo <= i["pub"] <= as_of]
    keep.sort(key=lambda i: i["pub"], reverse=True)
    seen, out = set(), []
    for i in keep:                       # drop syndicated duplicates (same headline)
        k = i["title"].lower()[:90]
        if k in seen:
            continue
        seen.add(k)
        out.append(i)
        if len(out) >= n:
            break
    meta = {"n_raw": len(items) + len(blocked), "n_kept": len(out), "n_dropped_future": len(future),
            "n_undated": len(undated), "n_blocked_pm": len(blocked),
            "max_pub": max((i["pub"] for i in out), default=None),
            "items": [[i["pub"].isoformat(timespec="seconds"), i["source"][:40], i["title"][:160]] for i in out]}
    if meta["max_pub"] is not None:
        meta["max_pub"] = meta["max_pub"].isoformat(timespec="seconds")
    return out, meta


def google_news(query: str, as_of: datetime, lookback_days: int = 30, n: int = 12,
                http_get: Callable | None = None) -> tuple[str, dict]:
    get = http_get or _http_get_text
    params = {"q": f"{query} when:{lookback_days}d", "hl": "en-US", "gl": "US", "ceid": "US:en"}
    raw = get("https://news.google.com/rss/search", params=params)
    items, meta = filter_news(parse_rss(raw), as_of, lookback_days, n)
    meta["query"] = query
    lines = [f"- {i['pub'].strftime('%Y-%m-%d %H:%MZ')} | {i['source']} | {i['title']}" for i in items]
    return "\n".join(lines), meta


# ---------------------------------------------------------------------------------------------------------------
# Event -> prompt -> samples -> per-market probabilities
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class MarketIn:
    ticker: str
    title: str
    yes_sub_title: str = ""
    rules_primary: str = ""
    rules_secondary: str = ""
    close_time: str = ""
    expected_expiration_time: str = ""


@dataclass
class EventIn:
    event_ticker: str
    title: str
    sub_title: str = ""
    category: str = ""
    series_ticker: str = ""
    settlement_sources: list[str] = field(default_factory=list)
    markets: list[MarketIn] = field(default_factory=list)

    @classmethod
    def from_api(cls, ev: dict, markets: list[dict]) -> "EventIn":
        srcs = [s.get("name", "").strip() for s in (ev.get("settlement_sources") or []) if s.get("name")]
        return cls(event_ticker=ev.get("event_ticker", ""), title=ev.get("title", ""), sub_title=ev.get("sub_title", ""),
                   category=ev.get("category", ""), series_ticker=ev.get("series_ticker", ""),
                   settlement_sources=srcs[:8],
                   markets=[MarketIn(ticker=m["ticker"], title=m.get("title", ""), yes_sub_title=m.get("yes_sub_title", ""),
                                     rules_primary=m.get("rules_primary", ""), rules_secondary=m.get("rules_secondary", ""),
                                     close_time=m.get("close_time", ""),
                                     expected_expiration_time=m.get("expected_expiration_time", ""))
                            for m in markets])

    def as_question(self) -> Question:
        """mbot Question so the official-data tools can match on the market text."""
        m0 = self.markets[0] if self.markets else MarketIn("", "")
        return Question(post_id=0, question_id=0, title=f"{self.title} {self.sub_title}".strip(), type="binary",
                        description=m0.rules_primary, resolution_criteria=m0.rules_primary,
                        fine_print=m0.rules_secondary)


_TEMPLATE = """You are forecasting yes/no contracts on a regulated US prediction exchange. All contracts below belong to one event; each resolves independently by its own rules.

Event: {title}{sub}
Category: {category}
Settlement sources named by the exchange: {sources}
{common_fine}
Contracts:
{contracts}

Research notes (gathered at {as_of} UTC; headlines and official data, may be incomplete or irrelevant):
{research}

Now is {as_of} UTC.
FORMAT: KALSHI_EVENT
Think it through briefly: (a) when and from which source the deciding fact becomes known, (b) the latest known value or the status quo, (c) the base rate and the typical movement over the time left, (d) for strikes of one quantity (ladders), keep probabilities monotone in the strike and coherent with each other. Read each contract's rules: the exact wording decides, not the headline.

End with exactly one line per contract, in the order above, in this form:
<TICKER>: NN%
"""

TEMPLATE_HASH = hashlib.sha256((PROMPT_VERSION + SYSTEM + _TEMPLATE).encode()).hexdigest()[:16]


def _fmt_ts(s: str) -> str:
    return s.replace("T", " ").replace("Z", "")[:16] + " UTC" if s else "unknown"


def build_event_prompt(ev: EventIn, research: str, as_of: datetime) -> str:
    secs = [m.rules_secondary.strip() for m in ev.markets if m.rules_secondary]
    common = secs[0] if secs and all(s == secs[0] for s in secs) else ""
    blocks = []
    for i, m in enumerate(ev.markets, 1):
        lines = [f"[{i}] {m.ticker}", f"    Title: {m.title}"]
        if m.yes_sub_title:
            lines.append(f"    YES outcome: {m.yes_sub_title}")
        lines.append(f"    Rules: {m.rules_primary.strip()[:900]}")
        if m.rules_secondary and not common:
            lines.append(f"    Fine print: {m.rules_secondary.strip()[:600]}")
        lines.append(f"    Trading closes {_fmt_ts(m.close_time)}; expected settlement {_fmt_ts(m.expected_expiration_time)}")
        blocks.append("\n".join(lines))
    return _TEMPLATE.format(title=ev.title, sub=f" -- {ev.sub_title}" if ev.sub_title else "",
                            category=ev.category or "unknown", sources=", ".join(ev.settlement_sources) or "(none listed)",
                            common_fine=f"Fine print common to all contracts: {common[:1200]}\n" if common else "",
                            contracts="\n".join(blocks), research=research or "(none)",
                            as_of=as_of.strftime("%Y-%m-%d %H:%M"))


def parse_event_answer(text: str, tickers: list[str]) -> dict[str, float]:
    """Last '<TICKER>: NN%' line per ticker -> {ticker: NN/100}. Tickers the text does not answer are absent."""
    out: dict[str, float] = {}
    for t in tickers:
        hits = re.findall(rf"^[\s>*\-`]*\[?\d*\]?\s*\**`?{re.escape(t)}`?\**\s*[:=]\s*\**\s*(\d{{1,3}}(?:\.\d+)?)\s*%",
                          text, flags=re.M | re.I)
        if hits:
            p = float(hits[-1]) / 100.0
            if 0.0 <= p <= 1.0:
                out[t] = p
    return out


def mock_event_answer(prompt: str, call_index: int = 0) -> str:
    tickers = re.findall(r"^\[\d+\] (\S+)$", prompt, flags=re.M)
    return "Mock reasoning (no LLM called).\n" + "\n".join(f"{t}: 50%" for t in tickers)


@dataclass
class EventForecast:
    event_ticker: str
    as_of: datetime
    probs: dict[str, float] = field(default_factory=dict)          # final (median, clipped)
    raw_median: dict[str, float] = field(default_factory=dict)
    samples: list[dict] = field(default_factory=list)
    research_meta: dict = field(default_factory=dict)
    prompt_hash: str = ""
    template_hash: str = TEMPLATE_HASH
    prompt_version: str = PROMPT_VERSION
    cost_usd: float = 0.0
    error: str | None = None
    seconds: float = 0.0


class EventForecaster:
    def __init__(self, llms: list[BaseLLM], n_samples: int = 5, use_news: bool = True, use_tools: bool = True,
                 research_llm: BaseLLM | None = None, news_fn: Callable | None = None, tools=None,
                 min_valid: int = 2, max_parallel: int = 5, research_chars: int = 9000):
        if not llms:
            raise ValueError("need at least one LLM")
        self.llms, self.n, self.use_news, self.research_llm = llms, n_samples, use_news, research_llm
        self.news_fn = news_fn or google_news
        self.tools = (tools if tools is not None else default_tools()) if use_tools else []
        self.min_valid, self.max_parallel, self.research_chars = min_valid, max_parallel, research_chars

    # one shared research block per event (as mbot does), then N independent samples
    def research(self, ev: EventIn, as_of: datetime) -> tuple[str, dict, float]:
        parts, meta, cost = [], {}, 0.0
        if self.tools:
            res = run_tools(ev.as_question(), self.tools)
            meta["tools"] = [r.log_row() | {"summary": r.summary[:300]} for r in res]
            for r in res:
                if r.ok and r.summary:
                    parts.append(f"[data: {r.tool}, as of {r.asof}]\n{r.summary}")
        if self.use_news:
            try:
                txt, nm = self.news_fn(news_query(ev.title), as_of)
                meta["news"] = nm
                if txt:
                    parts.append(f"[news headlines, Google News RSS, published <= {as_of.strftime('%Y-%m-%d %H:%M')} UTC]\n{txt}")
            except Exception as e:  # noqa: BLE001
                meta["news"] = {"error": f"{type(e).__name__}: {str(e)[:150]}"}
        if self.research_llm is not None:
            q = (f"Research brief for forecasters, as of {as_of.strftime('%Y-%m-%d %H:%M')} UTC. Event: {ev.title} "
                 f"{ev.sub_title}. Contracts: " + "; ".join(f"{m.ticker} = {m.title} {m.yes_sub_title}" for m in ev.markets[:20])
                 + ". Search the web for the latest facts that decide these contracts (latest official value, scheduled "
                   "release date and source, status quo, recent news). Report only facts with their publication dates, "
                   "max 350 words, no probabilities.")
            try:
                r = self.research_llm.complete(q, system="You are a careful research assistant. Cite dates. No forecasts.")
                cost += r.cost_usd
                meta["web_brief"] = {"model": r.model, "cost_usd": round(r.cost_usd, 5), "chars": len(r.text),
                                     "web_search_requests": r.extra.get("web_search_requests")}
                parts.append(f"[web research brief, {as_of.strftime('%Y-%m-%d %H:%M')} UTC]\n{r.text.strip()}")
            except Exception as e:  # noqa: BLE001
                meta["web_brief"] = {"error": f"{type(e).__name__}: {str(e)[:150]}"}
        text = "\n\n".join(parts)
        if len(text) > self.research_chars:
            text = text[: self.research_chars] + "\n[... research truncated]"
        return text, meta, cost

    def forecast(self, ev: EventIn, as_of: datetime | None = None) -> EventForecast:
        t0 = time.time()
        as_of = as_of or datetime.now(timezone.utc)
        out = EventForecast(event_ticker=ev.event_ticker, as_of=as_of)
        research, meta, rcost = self.research(ev, as_of)
        out.research_meta = meta
        out.cost_usd += rcost
        prompt = build_event_prompt(ev, research, as_of)
        out.prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()[:16]
        tickers = [m.ticker for m in ev.markets]
        lock = threading.Lock()

        def one(i: int) -> dict:
            llm = self.llms[i % len(self.llms)]
            row = {"idx": i, "llm": llm.name}
            try:
                r = llm.complete(prompt, system=SYSTEM)
            except Exception as e:  # noqa: BLE001
                row["error"] = f"{type(e).__name__}: {str(e)[:200]}"
                return row
            parsed = parse_event_answer(r.text, tickers)
            row.update({"served": r.model, "cost_usd": round(r.cost_usd, 6), "tokens_in": r.input_tokens,
                        "tokens_out": r.output_tokens, "n_parsed": len(parsed), "probs": parsed,
                        "tail": r.text[-400:]})
            with lock:
                out.cost_usd += r.cost_usd
            return row

        with ThreadPoolExecutor(max_workers=min(self.max_parallel, self.n)) as ex:
            out.samples = list(ex.map(one, range(self.n)))
        for t in tickers:
            vals = [s["probs"][t] for s in out.samples if t in (s.get("probs") or {})]
            if len(vals) >= self.min_valid:
                med = agg.median_binary(vals)
                out.raw_median[t] = round(med, 4)
                out.probs[t] = round(agg.clip_binary(med, CLIP_LO, CLIP_HI), 4)
        if not out.probs:
            errs = "; ".join(str(s.get("error") or f"parsed {s.get('n_parsed')}") for s in out.samples)
            out.error = f"no market reached {self.min_valid} valid samples: {errs[:300]}"
        out.seconds = round(time.time() - t0, 1)
        return out


def mock_forecaster(n: int = 3, **kw) -> EventForecaster:
    return EventForecaster([MockLLM("mock", responder=mock_event_answer)], n_samples=n, **kw)

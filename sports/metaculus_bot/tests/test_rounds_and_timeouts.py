"""Two bugs found by the compete session, fixed 2026-12-26 before any live run:
(1) GO / HOLD / mean-KILL could come after ONE MiniBench round, the written rule says two closed rounds;
(2) attempts that timed out inside the client were booked at $0, so the monthly cap was soft."""
import copy
import json
from datetime import datetime, timedelta, timezone

import pytest
import requests
from conftest import FIX

from mbot import evaluate as ev
from mbot.forecaster import Forecaster
from mbot.ledger import Ledger, SpendCapExceeded, SpendGuard
from mbot.llm import AnthropicLLM, LLMError, LLMRefusal, OpenAICompatLLM
from mbot.questions import questions_from_post
from mbot.research import Researcher

T0 = datetime(2026, 12, 14, 12, tzinfo=timezone.utc)
SPEND = {"2026-12": 30.0}


def post(i, opened, closes, score=6.0, res="yes", did=True):
    p = copy.deepcopy(json.loads((FIX / "resolved" / "9101.json").read_text()))
    q = p["question"]
    p["id"], q["post_id"], q["id"] = 9000 + i, 9000 + i, 70000 + i
    iso = lambda d: d.isoformat().replace("+00:00", "Z")  # noqa: E731
    for o in (p, q):
        o["open_time"], o["scheduled_close_time"] = iso(opened), iso(closes)
    q["resolution"] = res
    q["my_forecasts"] = {"latest": {"forecast_values": [0.4, 0.6]}, "score_data": {"spot_peer_score": score}} if did else {}
    return p


class API:
    def __init__(self, posts):
        self.posts = posts

    def list_posts(self, t, statuses="open", page_size=50, max_pages=20, extra=None):
        return self.posts


def verdict(posts, now, tmp_path):
    got = ev.collect(API(posts), Ledger(tmp_path / "l.jsonl"), ["minibench"], T0 - timedelta(hours=1), now=now)
    return ev.decide(got["eligible"], got["forecast"], got["scores"], SPEND, 50, rounds_complete=got["rounds_complete"]), got


def round_(r, n=45, score=6.0, start=0, **k):
    o = T0 + timedelta(days=14 * r)
    return [post(start + i, o + timedelta(hours=i), o + timedelta(days=5), score, **k) for i in range(n)]


def test_one_good_round_is_pending(tmp_path):
    d, got = verdict(round_(0), T0 + timedelta(days=13), tmp_path)
    assert len(got["scores"]) == 45 and d["verdict"] == "PENDING"
    d, _ = verdict(round_(0, score=-9.0), T0 + timedelta(days=13), tmp_path)      # a bad mean must wait too
    assert d["verdict"] == "PENDING"
    d, got = verdict(round_(0), T0 + timedelta(days=15), tmp_path)                 # round 1 over, round 2 not
    assert got["rounds_complete"] == 1 and d["verdict"] == "PENDING"


def test_second_round_must_be_closed(tmp_path):
    two = round_(0) + round_(1, start=100)
    still_open = post(999, T0 + timedelta(days=15), T0 + timedelta(days=40), res=None, did=False)
    now = T0 + timedelta(days=29)
    assert verdict(two + [still_open], now, tmp_path)[0]["verdict"] == "PENDING"
    d, got = verdict(two, now, tmp_path)
    assert got["rounds_complete"] == 2 and d["verdict"] == "GO"


def test_a_skipped_fortnight_is_not_a_round(tmp_path):
    d, got = verdict(round_(0), T0 + timedelta(days=60), tmp_path)
    assert got["rounds_complete"] == 1 and d["verdict"] == "PENDING"


def test_scores_after_the_window_are_not_used(tmp_path):
    three = round_(0) + round_(1, start=100) + round_(2, start=200, score=-50.0)
    d, got = verdict(three, T0 + timedelta(days=43), tmp_path)
    assert got["rounds_complete"] == 3 and len(got["scores"]) == 90 and d["verdict"] == "GO"
    thin = round_(0, 15) + round_(1, 15, start=100) + round_(2, 15, start=200)     # under 40 after two: add round 3
    d, got = verdict(thin, T0 + timedelta(days=43), tmp_path)
    assert len(got["scores"]) == 45 and d["verdict"] == "GO"


def test_early_stops_do_not_wait_for_rounds():
    assert ev.decide(60, 50, [9.0] * 45, SPEND, 50, rounds_complete=0)["verdict"] == "KILL"
    assert ev.decide(5, 5, [], {"2026-12": 50.5}, 50, rounds_complete=0)["verdict"] == "KILL"
    assert ev.decide(60, 58, [6.0] * 45, SPEND, 50)["verdict"] == "PENDING"        # rounds not given: never GO


# ---------------------------------------------------------------- money
OK = {"model": "openai/gpt-6.2-sol", "choices": [{"message": {"content": "Probability: 30%"}, "finish_reason": "stop"}],
      "usage": {"prompt_tokens": 100, "completion_tokens": 50, "cost": 0.0123}}


class HTTP:
    def __init__(self, seq):
        self.seq, self.n = list(seq), 0

    def __call__(self, url, **k):
        x = self.seq[self.n]
        self.n += 1
        if isinstance(x, Exception):
            raise x
        r = requests.Response()
        r.status_code, r._content = x[0], json.dumps(x[1]).encode()
        return r


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr("mbot.llm.time.sleep", lambda s: None)


def run_one(seq, cfg, tmp_path, cap=50.0):
    llm = OpenAICompatLLM("openai/gpt-6.2-sol", "k", "https://openrouter.ai/api/v1", "openrouter", http_post=HTTP(seq))
    led = Ledger(tmp_path / "f.jsonl")
    cfg.n_samples = 1
    f = Forecaster([llm], Researcher(tools=[], use_news=False), cfg, guard=SpendGuard(led, cap), ledger=led)
    q = questions_from_post(json.loads((FIX / "resolved" / "9101.json").read_text()))[0]
    f.forecast(q)
    rows = [r for r in led.rows() if r["kind"] in ("llm_call", "llm_error")]
    return rows, llm, f


def test_three_timeouts_leave_three_worst_cases(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(OpenAICompatLLM, "worst_case_cost", lambda self, p: 0.5)
    rows, _, f = run_one([requests.ReadTimeout("slow")] * 3, cfg, tmp_path)
    assert len(rows) == 1 and rows[0]["kind"] == "llm_error" and rows[0]["cost_usd"] == pytest.approx(1.5)
    assert f.guard.spent == pytest.approx(1.5) and Ledger(tmp_path / "f.jsonl").spent_month(datetime.now(timezone.utc)) == pytest.approx(1.5)


def test_timeouts_before_a_success_are_booked(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(OpenAICompatLLM, "worst_case_cost", lambda self, p: 0.5)
    rows, _, _ = run_one([requests.ReadTimeout("slow"), requests.ConnectionError("Connection aborted."), (200, OK)], cfg, tmp_path)
    assert rows[0]["kind"] == "llm_call" and rows[0]["cost_usd"] == pytest.approx(1.0123)


def test_never_sent_costs_nothing(cfg, tmp_path, monkeypatch):
    from urllib3.exceptions import MaxRetryError, NewConnectionError
    monkeypatch.setattr(OpenAICompatLLM, "worst_case_cost", lambda self, p: 0.5)
    offline = requests.ConnectionError(MaxRetryError(None, "/", NewConnectionError(None, "no route")))
    rows, _, _ = run_one([requests.ConnectTimeout("t"), offline, offline], cfg, tmp_path)
    assert rows[0]["cost_usd"] == 0.0


def test_cap_covers_every_attempt(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(OpenAICompatLLM, "worst_case_cost", lambda self, p: 0.5)
    try:
        rows, llm, f = run_one([requests.ReadTimeout("slow")] * 3, cfg, tmp_path, cap=1.2)      # 3 x 0.5 would not fit
    except SpendCapExceeded:
        return
    assert llm._post.n == 0 and f.guard.spent <= 1.2


def test_paid_refusal_is_booked(cfg, tmp_path):
    bad = copy.deepcopy(OK)
    bad["choices"][0]["finish_reason"] = "content_filter"
    rows, _, _ = run_one([(200, bad)], cfg, tmp_path)
    assert rows[0]["refusal"] is True and rows[0]["cost_usd"] == pytest.approx(0.0123)


class APITimeoutError(Exception):
    pass


class FakeAnthropic:
    """client.messages.stream(**kw) that fails `fails` times, then answers."""
    def __init__(self, fails):
        self.fails, self.n, self.messages = fails, 0, self
        self.beta = self

    def stream(self, **kw):
        self.n += 1
        if self.n <= self.fails:
            raise APITimeoutError("timed out")
        import types
        usage = types.SimpleNamespace(input_tokens=1000, output_tokens=100, cache_read_input_tokens=0, cache_creation_input_tokens=0)
        msg = types.SimpleNamespace(stop_reason="end_turn", content=[types.SimpleNamespace(type="text", text="Probability: 30%")],
                                    usage=usage, model="claude-opus-5-5")
        class S:
            __enter__ = lambda s: s                                        # noqa: E731
            __exit__ = lambda s, *a: False                                 # noqa: E731
            get_final_message = lambda s: msg                              # noqa: E731
        return S()


def test_anthropic_counts_each_timeout():
    r = AnthropicLLM("claude-opus-5-5", client=FakeAnthropic(2)).complete("q")
    assert r.maybe_billed == 2 and r.cost_usd == pytest.approx((1000 * 4 + 100 * 20) / 1e6)
    with pytest.raises(LLMError) as e:
        AnthropicLLM("claude-opus-5-5", client=FakeAnthropic(9)).complete("q")
    assert e.value.maybe_billed == 3 and not isinstance(e.value, LLMRefusal)

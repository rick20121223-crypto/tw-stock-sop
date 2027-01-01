"""績效頁的放行門檻面板：要列出策略與0050的回撤，且0050要抓到最後一個淨值日。

用 streamlit 的 AppTest 跑真的頁面，帳本與0050序列換成假的，不打API。
"""
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import backtest.data_fetch as data_fetch
import ledger_store
from ledger_store import Account
from performance import DailyEquity, Fill

PAGE = str(Path(__file__).parent / "pages" / "6_績效統計.py")
DAYS = [date(2026, 3, 2) + timedelta(days=i) for i in range(5)]


def _fills():
    out = []
    for side, d, px in (("買", DAYS[0], 100.0), ("賣", DAYS[1], 110.0)):
        out.append(Fill(id=side, account_id="a", code="2330", side=side, price=px,
                        shares=1000, fill_date=d, fee=0.0, tax=0.0, source="system"))
    return out


def _run(monkeypatch, bench_days):
    equity = [DailyEquity("a", d, v, 0.0, v, v - 1e6)
              for d, v in zip(DAYS, [1e6, 0.9e6, 1e6, 1.1e6, 1.2e6])]
    store = SimpleNamespace(
        list_accounts=lambda: [Account(account_id="a", label="測試", initial_capital=1e6)],
        list_fills=lambda account_id=None: _fills(),
        list_daily_equity=lambda account_id=None: equity)
    monkeypatch.setattr(ledger_store, "get_ledger_store", lambda: store)
    monkeypatch.setattr(ledger_store, "require_pin", lambda: True)
    monkeypatch.setattr(ledger_store, "get_secret", lambda *a, **k: "x")
    requested = {}

    def fake_fetch(code, market, start, end, token=""):
        requested.update(start=start, end=end)
        px = dict(zip(DAYS, [50.0, 40.0, 45.0, 50.0, 55.0]))
        rows = [(d.isoformat(), px[d]) for d in bench_days if start <= d.isoformat() <= end]
        df = pd.DataFrame(rows, columns=["date", "close"])
        return df.assign(open=df["close"], max=df["close"], min=df["close"])

    monkeypatch.setattr(data_fetch, "fetch_total_return_daily", fake_fetch)
    at = AppTest.from_file(PAGE, default_timeout=60).run()
    assert not at.exception, at.exception
    return at, requested


def _metrics(at):
    return {m.label: m.value for m in at.metric}


def test_page_lists_both_drawdowns(monkeypatch):
    at, requested = _run(monkeypatch, DAYS)
    m = _metrics(at)
    assert m["策略最大回撤（每日淨值）"] == "10.0%"
    assert m["0050含息最大回撤（同期）"] == "20.0%"
    # 最後一筆平倉在第2天，但淨值記到第5天，0050也要抓到第5天
    assert requested["end"] == DAYS[-1].isoformat()


def test_page_says_undetermined_when_0050_has_a_hole(monkeypatch):
    at, _ = _run(monkeypatch, [d for d in DAYS if d != DAYS[2]])
    assert _metrics(at)["0050含息最大回撤（同期）"] == "—"
    shown = [w.value for w in at.warning]
    assert any("無法判定" in w and DAYS[2].isoformat() in w for w in shown), shown

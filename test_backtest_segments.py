"""分段回測（--train / --test）：兩段各自獨立、不看未來、股票池不重建。"""
import sys
from datetime import date, timedelta
from unittest import mock

import numpy as np
import pandas as pd
import pytest

import backtest.data_fetch as data_fetch
import run_paper_backtest as rp

TRAIN, TEST = "2023-01-01:2024-12-31", "2025-01-01:2026-12-24"


def _parse(argv):
    with mock.patch.object(sys, "argv", ["run_paper_backtest.py"] + argv):
        return rp._parse_args()


# --- 參數 ---
def test_no_flags_means_no_segments():
    assert rp._segments(_parse([])) == []


def test_both_segments_in_order():
    got = rp._segments(_parse(["--test", TEST, "--train", TRAIN]))
    assert got == [("調參段", "2023-01-01", "2024-12-31"), ("驗證段", "2025-01-01", "2026-12-24")]


def test_train_alone_is_allowed():
    """調參段沒過就不跑驗證段，所以要能只跑一段。"""
    assert [s[0] for s in rp._segments(_parse(["--train", TRAIN]))] == ["調參段"]


@pytest.mark.parametrize("argv", [
    ["--train", "2023-01-01"], ["--train", "2023-01-01:"], ["--train", "2023-1-1:2024-12-31"],
    ["--train", "2024-12-31:2023-01-01"], ["--train", "a:b"],
    ["--train", TRAIN, "--test", "2024-12-31:2026-12-24"],  # 重疊一天
    ["--train", TEST, "--test", TRAIN],                     # 順序顛倒
    ["--train", TRAIN, "--start", "2023-01-01"], ["--test", TEST, "--end", "2026-12-24"],
])
def test_bad_segments_raise(argv):
    with pytest.raises(ValueError):
        rp._segments(_parse(argv))


# --- 端到端：假的 FinMind，真的載入／判讀／回放 ---
# 判讀一次約 0.1 秒，所以期間取得短、基準結果整個檔案共用一份。
CODES = ["1111", "2222"]
SEGS = [("調參段", "2024-06-03", "2024-06-28"), ("驗證段", "2024-07-01", "2024-07-26")]


def _fake_market(future_scale=1.0):
    """假行情：穩定上漲帶雜訊。調參段迄日之後的價格乘上 future_scale，
    用來檢查未來資料有沒有漏進來。"""
    days = pd.bdate_range("2023-01-02", "2024-12-31")
    out = {}
    for i, code in enumerate(CODES + ["0050"]):
        rng = np.random.default_rng(i)
        close = 100 * np.exp(np.cumsum(rng.normal(0.0015, 0.012, len(days))))
        close = np.where(days > pd.Timestamp(SEGS[0][2]), close * future_scale, close).round(2)
        out[code] = pd.DataFrame({
            "date": days.strftime("%Y-%m-%d"), "stock_id": code, "open": close,
            "max": (close * 1.01).round(2), "min": (close * 0.99).round(2),
            "close": close, "volume": 5_000_000})
    return out


def _run_segments(market, cache, segs):
    """回傳 (結果, 價格查詢的區間, 問過的股票池日期)。"""
    calls, asked = set(), []

    def prices(code, market_, start, end, token=""):
        calls.add((start, end))
        df = market[code]
        return df[(df["date"] >= start) & (df["date"] <= end)].reset_index(drop=True)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(data_fetch, "CACHE_DIR", cache)
        mp.setattr(data_fetch, "get_stock_data", prices)
        mp.setattr(data_fetch, "fetch_finmind", lambda *a, **k: pd.DataFrame())
        mp.setattr(rp, "_build_watchlist", lambda u, n, as_of: asked.append(as_of)
                   or [(c, c, "TW") for c in CODES])
        mp.setattr(rp, "_build_liquidity_snapshot", lambda *a, **k: pytest.fail("不可以重建快照"))
        args = _parse(["--mode", "long_only", "--universe", "liquidity", "--stop-scenario", "MA35"])
        return rp.run_segments(args, segs, ""), calls, asked


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return _run_segments(_fake_market(), tmp_path_factory.mktemp("base"), SEGS)


def test_each_segment_restarts_with_full_capital_and_no_positions(base):
    train, test = base[0]
    assert train["fills"] and test["fills"]
    for r, (name, start, end) in zip((train, test), SEGS):
        assert r["segment"] == (name, start, end)
        assert r["initial_capital"] == 1_000_000.0
        assert all(start <= d <= end for d in r["dates"])
        held = {}
        for f in r["fills"]:
            held[f.code] = held.get(f.code, 0) + (f.shares if f.side == "買" else -f.shares)
            assert held[f.code] >= 0, "賣出了這一段沒買過的部位"
    assert train["gate"].benchmark_drawdown_pct is not None


def test_warmup_reaches_back_but_never_past_the_segment_end(base):
    want = {((date.fromisoformat(s) - timedelta(days=rp.WARMUP_CALENDAR_DAYS)).isoformat(), e)
            for _, s, e in SEGS}
    assert base[1] == want


def test_universe_is_the_2023_snapshot_in_both_segments(base):
    assert base[2] == ["2023-01-01", "2023-01-01"]


def test_data_after_the_segment_end_does_not_change_the_result(base, tmp_path):
    a = base[0][0]
    b = _run_segments(_fake_market(3.0), tmp_path, SEGS[:1])[0][0]
    assert a["equity_curve"] == b["equity_curve"]
    assert [(f.code, f.side, f.fill_date, f.shares, f.price) for f in a["fills"]] == \
           [(f.code, f.side, f.fill_date, f.shares, f.price) for f in b["fills"]]


def test_a_code_that_fails_to_load_stops_the_segment(tmp_path):
    market = _fake_market()
    market["2222"] = market["2222"].iloc[:0]
    with pytest.raises(RuntimeError, match="2222"):
        _run_segments(market, tmp_path, SEGS[:1])


# --- 輸出 ---
def test_output_tag_separates_segments():
    base = {"mode": "long_only", "universe": "liquidity", "stop_scenario": "MA35",
            "slippage_pct": 0.0, "signal_price": "adjusted",
            "priority_sort_key": "avg_trade_value_20d", "max_holdings_count": 8}
    tags = {rp._output_tag(base)} | {rp._output_tag({**base, "segment": s}) for s in SEGS}
    assert len(tags) == 3
    assert all("/" not in t and ":" not in t and " " not in t for t in tags)


def test_segment_table_lists_every_required_column(base):
    table = rp._segment_table(base[0])
    header = table.splitlines()[0]
    for col in ("區段", "滑價", "報酬", "0050含息報酬", "最大回撤", "0050最大回撤", "平均R",
                "勝率", "已平倉", "平均投入比例", "放行門檻"):
        assert col in header
    assert len(table.splitlines()) == 4
    assert "調參段" in table and "驗證段" in table


def test_v1_rules_file_is_the_2026_12_26_behaviour():
    """v1＝12/26 版（2027-01-01 使用者決定）：之後加的試單與平台優先都要關著。"""
    import yaml
    with open(rp.Path(rp.__file__).with_name("sop_rules_v1.yaml"), encoding="utf-8") as f:
        rules = yaml.safe_load(f)
    assert rules["entry_rules"]["trial"]["allow_below_key_ma"] is False
    assert rules["indicators"]["left_side_platform"]["priority_over_key_ma"] is False

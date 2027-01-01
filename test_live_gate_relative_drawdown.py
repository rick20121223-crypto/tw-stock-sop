"""放行門檻的回撤條件：策略每日淨值回撤 ≤ 同期 0050 含息的每日淨值回撤。

2027-01-01 起預設 drawdown_mode="relative_0050"，可切回 "fixed"（固定 15%）。
0050 缺任何一天報價就是「無法判定」：沿用前一日價格會讓回撤看起來比較淺或
根本沒有，那是猜的數字。已知停牌日（分割換發）不是缺漏，列在設定檔裡。
"""
from datetime import date

import pytest

from performance import TRADING_RULES, PerformanceStats, check_live_trading_gate

DAYS = [date(2026, 1, 5), date(2026, 1, 6), date(2026, 1, 7), date(2026, 1, 8)]


def _rules(mode="relative_0050", suspensions=()):
    return {"live_trading_gate": {
        "min_trade_count": 30, "drawdown_mode": mode, "max_drawdown_pct": 0.15,
        "require_beat_benchmark": True,
        "benchmark_suspension_dates": list(suspensions)}}


def _stats(n=30):
    return PerformanceStats(
        total_trades=n, win_rate=0.5, avg_win=1.0, avg_loss=-1.0, payoff_ratio=1.0,
        expectancy=0.0, avg_r_multiple=0.0, trades_with_r=n, equity_curve=[],
        max_drawdown=0.0, avg_holding_days=1.0)


def _curve(values, days=DAYS):
    return list(zip(days, [v * 10_000.0 for v in values]))


def _gate(strategy, bench, n=30, pr=0.2, br=0.1, **rules):
    return check_live_trading_gate(
        _stats(n), 1_000_000.0, portfolio_return=pr, benchmark_return=br,
        equity_curve=strategy, benchmark_prices=bench, rules=_rules(**rules))


BENCH_20 = list(zip(DAYS, [50.0, 40.0, 45.0, 55.0]))  # 回撤 20%


def test_default_config_is_relative_to_0050():
    cfg = TRADING_RULES["live_trading_gate"]
    assert cfg["drawdown_mode"] == "relative_0050"
    assert cfg["max_drawdown_pct"] == 0.15  # 切回 fixed 時用的值
    assert cfg["min_trade_count"] == 30 and cfg["require_beat_benchmark"] is True


def test_equal_drawdown_passes():
    g = _gate(_curve([100, 80, 90, 120]), BENCH_20)
    assert g.status == "達標" and g.passed and g.max_drawdown_ok
    assert g.max_drawdown_pct == pytest.approx(0.20)
    assert g.benchmark_drawdown_pct == pytest.approx(0.20)


def test_slightly_deeper_than_0050_fails():
    g = _gate(_curve([100, 79, 90, 120]), BENCH_20)
    assert g.status == "未達標" and not g.max_drawdown_ok


def test_fixed_mode_goes_back_to_15_percent():
    g = _gate(_curve([100, 80, 90, 120]), BENCH_20, mode="fixed")
    assert g.status == "未達標" and not g.max_drawdown_ok
    assert g.benchmark_drawdown_pct == pytest.approx(0.20)  # 仍列出供對照
    assert _gate(_curve([100, 86, 90, 120]), BENCH_20, mode="fixed").passed


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        _gate(_curve([100, 90, 95, 120]), BENCH_20, mode="relativ_0050")


@pytest.mark.parametrize("missing", [0, 1, 3])
@pytest.mark.parametrize("mode", ["relative_0050", "fixed"])
def test_any_missing_0050_day_is_undetermined(missing, mode):
    """首日、中間、末日缺都一樣。缺首日時即使有更早的報價也不可以沿用。"""
    bench = [(date(2026, 1, 2), 50.0)] + [b for i, b in enumerate(BENCH_20) if i != missing]
    g = _gate(_curve([100, 99, 110, 120]), bench, mode=mode)
    assert g.status == "無法判定" and not g.passed
    assert g.benchmark_drawdown_pct is None
    assert g.benchmark_missing_dates == [DAYS[missing]]


@pytest.mark.parametrize("bench", [None, []])
def test_no_0050_at_all_is_undetermined(bench):
    g = _gate(_curve([100, 99, 110, 120]), bench)
    assert g.status == "無法判定" and not g.passed


def test_missing_benchmark_return_is_undetermined():
    g = _gate(_curve([100, 99, 110, 120]), BENCH_20, br=None)
    assert g.status == "無法判定" and not g.passed


def test_undetermined_wins_over_too_few_trades():
    assert _gate(_curve([100, 99, 110, 120]), [], n=3).status == "無法判定"
    assert _gate(_curve([100, 99, 110, 120]), BENCH_20, n=3).status == "資料不足"


@pytest.mark.parametrize("bad", [float("nan"), 0.0])
def test_unusable_0050_price_counts_as_missing(bad):
    bench = [(d, bad if i == 1 else p) for i, (d, p) in enumerate(BENCH_20)]
    assert _gate(_curve([100, 99, 110, 120]), bench).status == "無法判定"


def test_known_suspension_day_carries_the_previous_price():
    bench = [b for i, b in enumerate(BENCH_20) if i != 2]
    g = _gate(_curve([100, 80, 90, 120]), bench, suspensions=["2026-01-07"])
    assert g.status == "達標"
    assert g.benchmark_drawdown_pct == pytest.approx(0.20)


def test_suspension_on_the_first_day_without_an_earlier_price_is_undetermined():
    g = _gate(_curve([100, 99, 110, 120]), BENCH_20[1:], suspensions=["2026-01-05"])
    assert g.status == "無法判定"


def test_config_lists_the_2025_split_halt():
    got = [str(d) for d in TRADING_RULES["live_trading_gate"]["benchmark_suspension_dates"]]
    assert got == ["2025-06-11", "2025-06-12", "2025-06-13", "2025-06-16", "2025-06-17"]


def test_0050_drawdown_outside_the_strategy_window_does_not_count():
    """0050 在策略期間之前崩過，不能拿來放寬門檻。"""
    bench = [(date(2025, 12, 1), 100.0)] + list(zip(DAYS, [50.0, 49.0, 50.0, 55.0]))
    g = _gate(_curve([100, 90, 95, 120]), bench)
    assert g.benchmark_drawdown_pct == pytest.approx(0.02)
    assert g.status == "未達標"


def test_iso_string_dates_work():
    """回測的淨值曲線用字串日期，績效頁用 date。"""
    curve = [(d.isoformat(), v) for d, v in _curve([100, 80, 90, 120])]
    assert _gate(curve, BENCH_20).status == "達標"


def test_no_strategy_equity_curve_still_does_not_pass():
    g = _gate([], BENCH_20)
    assert not g.passed and g.max_drawdown_pct is None

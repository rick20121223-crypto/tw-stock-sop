"""run_paper_backtest 的純函式部分。

主流程本身是 I/O 密集（抓 FinMind、讀封存檔、逐日回放），不適合放進離線
測試——那幾塊的正確性由 paper_engine / multi_timeframe_check / performance
各自的測試負責。這裡只測三個「算錯了不會有症狀」的小函式。
"""
import pandas as pd

import run_paper_backtest as rpb


def _frames(code_rows):
    """_trading_dates() 吃的是 load_frames 的產出結構。"""
    return {code: {"name": code, "frames": {"日": df}, "overrides": {}}
            for code, df in code_rows.items()}


# _price_lookup_from() 改吃「未還原日線」的 {code: DataFrame}——成交與損益的
# 價格來源跟訊號用的還原序列是分開的兩份資料（見 test_price_basis.py）。


def _daily(days, closes, volumes, opens=None):
    return pd.DataFrame({
        "date": days,
        "open": opens or closes,
        "max": [c + 1 for c in closes],
        "min": [c - 1 for c in closes],
        "close": closes,
        "volume": volumes,
    })


def test_trading_dates_is_a_union_not_an_intersection():
    """某檔停牌或剛上市，不該讓整個回測少掉那一天。"""
    loaded = _frames({
        "1111": _daily(["2026-12-16", "2026-12-17", "2026-12-18"], [10.0] * 3, [100.0] * 3),
        "2222": _daily(["2026-12-17"], [20.0], [200.0]),
    })
    assert rpb._trading_dates(loaded, None, None) == [
        "2026-12-16", "2026-12-17", "2026-12-18"]


def test_trading_dates_respects_the_range():
    loaded = _frames({"1111": _daily(
        ["2026-12-15", "2026-12-16", "2026-12-17"], [10.0] * 3, [100.0] * 3)})
    assert rpb._trading_dates(loaded, "2026-12-16", "2026-12-16") == ["2026-12-16"]


def test_price_lookup_returns_none_on_the_first_bar():
    """第一根K棒沒有前一天收盤價，就沒辦法判斷漲跌停鎖死——回 None 讓
    fill_rules 當作「還不知道能不能成交」，不要拿 NaN 去比大小。"""
    raw_daily = {"1111": _daily(["2026-12-16", "2026-12-17"], [10.0, 11.0], [100.0, 100.0])}
    lookup, _ = rpb._price_lookup_from(raw_daily)

    assert lookup("1111", "2026-12-16") is None
    assert lookup("1111", "2026-12-17") == {"open": 11.0, "close": 11.0, "prev_close": 10.0}
    assert lookup("9999", "2026-12-17") is None


def test_avg_trade_value_is_price_times_volume_not_a_proxy():
    """trading_rules.yaml 的 priority.sort_key 指定的是 avg_trade_value_20d。
    第一版我拿收盤價當代理值，那會讓那條設定名存實亡——高價低量股會排到
    低價高量股前面。"""
    days = ["2026-12-%02d" % d for d in (14, 15, 16)]
    raw_daily = {
        "high_price_low_volume": _daily(days, [1000.0] * 3, [10.0] * 3),
        "low_price_high_volume": _daily(days, [10.0] * 3, [100_000.0] * 3),
    }
    _, tables = rpb._price_lookup_from(raw_daily)

    expensive = rpb._avg_trade_value(tables, "high_price_low_volume", days[-1])
    liquid = rpb._avg_trade_value(tables, "low_price_high_volume", days[-1])
    assert expensive == 1000.0 * 10
    assert liquid == 10.0 * 100_000
    assert liquid > expensive, "成交值大的才該排前面，不是股價高的"


def test_avg_trade_value_uses_a_rolling_window():
    """成交量暴增的那一天不該讓整段歷史都看起來很有量（滾動平均，不是
    拿最後一天的量當代表）。"""
    days = ["2026-12-%02d" % d for d in range(10, 20)]
    volumes = [100.0] * 9 + [1_000_000.0]
    _, tables = rpb._price_lookup_from({"1111": _daily(days, [10.0] * 10, volumes)})

    before = rpb._avg_trade_value(tables, "1111", days[-2])
    spike_day = rpb._avg_trade_value(tables, "1111", days[-1])
    assert before == 10.0 * 100
    assert before < spike_day < 10.0 * 1_000_000, "應該是均值，不是當天值"


def test_universe_version_records_mode_and_stock_pool_tag():
    """每筆 Order/Fill 都會記這個字串，之後才分得出某筆成交是哪一版股票池、
    哪個模式跑出來的。"""
    from performance import TRADING_RULES

    tag = rpb._universe_version("full_mtf")
    assert TRADING_RULES["stock_pool"]["version_tag"] in tag
    assert "full_mtf" in tag

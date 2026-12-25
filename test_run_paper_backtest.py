"""run_paper_backtest 的純函式部分。

資料載入（抓 FinMind、讀封存檔）是 I/O 密集、不放進離線測試——那幾塊的
正確性由 paper_engine / multi_timeframe_check / performance 各自的測試負責。
這裡測兩種東西：那幾個「算錯了不會有症狀」的小函式，以及 _replay() 逐日
回放本身（訊號怎麼來由 callback 餵，所以不需要任何 I/O）。
"""
from datetime import date

import pandas as pd
import pytest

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


def test_benchmark_series_are_date_price_tuples(monkeypatch):
    """compare_to_benchmark() 要的是 (date, 收盤價) 的序列，不是 DataFrame。
    型別轉換錯了的話它會回 None，而 None 的意思是「無法確認優於0050」——
    放行門檻會因此永遠不過，而且看起來像是策略不夠好，不像是接線接錯。"""
    import backtest.data_fetch as data_fetch

    df = pd.DataFrame({"date": ["2026-12-17", "2026-12-18"], "close": [100.0, 110.0]})
    monkeypatch.setattr(data_fetch, "fetch_continuity_adjusted_daily", lambda *a, **k: df)
    monkeypatch.setattr(data_fetch, "fetch_total_return_daily", lambda *a, **k: df)

    out = rpb._benchmark_prices("", "2026-01-01", "2026-12-18")
    for key in ("total_return", "price_only"):
        assert out[key] == [(date(2026, 12, 17), 100.0), (date(2026, 12, 18), 110.0)], key


def test_benchmark_uses_total_return_for_the_gate(monkeypatch):
    """放行門檻要用**含息**那份對照。用純價格的話 0050 的報酬被低估，門檻
    會變得比實際好過——那是往危險方向錯（見 _benchmark_prices 的 docstring：
    回測這邊收不到股利，所以這個對照本來就該對策略不利）。"""
    import backtest.data_fetch as data_fetch

    total_return = pd.DataFrame({"date": ["2026-01-02", "2026-12-18"], "close": [100.0, 130.0]})
    price_only = pd.DataFrame({"date": ["2026-01-02", "2026-12-18"], "close": [100.0, 120.0]})
    monkeypatch.setattr(data_fetch, "fetch_total_return_daily", lambda *a, **k: total_return)
    monkeypatch.setattr(data_fetch, "fetch_continuity_adjusted_daily", lambda *a, **k: price_only)

    out = rpb._benchmark_prices("", "2026-01-01", "2026-12-18")
    assert out["total_return"][-1][1] > out["price_only"][-1][1], (
        "含息序列的期末值應該高於純價格序列（配息被補回來了）")


def test_benchmark_handles_missing_data(monkeypatch):
    """0050 抓不到時回空序列，讓 compare_to_benchmark 回 None、門檻保守地
    判不過——不要在這裡編一個報酬率出來。"""
    import backtest.data_fetch as data_fetch

    empty = pd.DataFrame(columns=["date", "close"])
    monkeypatch.setattr(data_fetch, "fetch_total_return_daily", lambda *a, **k: empty)
    monkeypatch.setattr(data_fetch, "fetch_continuity_adjusted_daily", lambda *a, **k: empty)

    out = rpb._benchmark_prices("", "2026-01-01", "2026-12-18")
    assert out == {"total_return": [], "price_only": []}


def test_position_stops_take_the_latest_buy(monkeypatch):
    """同一檔加碼過的話，停損價要用**最後一次**買進記錄的那個——最新那次的
    判斷才是當下的防守位置。平倉後再進場也一樣，舊的停損價不該跟著新部位。"""
    from performance import Fill, Position

    fills = [
        Fill(account_id="bt", code="2330", side="買", price=100.0, shares=1000,
             fill_date=date(2026, 12, 15), fee=20.0, planned_stop_loss=90.0),
        Fill(account_id="bt", code="2330", side="買", price=110.0, shares=500,
             fill_date=date(2026, 12, 17), fee=20.0, planned_stop_loss=99.0),
        Fill(account_id="bt", code="2303", side="買", price=50.0, shares=2000,
             fill_date=date(2026, 12, 16), fee=20.0, planned_stop_loss=45.0),
    ]
    positions = [Position(account_id="bt", code="2330", shares=1500, avg_cost=103.3)]

    stops = rpb._position_stops(fills, positions)
    assert stops == {"2330": 99.0}, "只該有持倉中的那檔，而且取最後一次買進的停損價"


def test_position_stops_ignores_sells_and_missing_stops():
    from performance import Fill, Position

    fills = [
        Fill(account_id="bt", code="2330", side="買", price=100.0, shares=1000,
             fill_date=date(2026, 12, 15), fee=20.0, planned_stop_loss=90.0),
        # 賣單的 planned_stop_loss 是 None，不可以把停損價洗掉
        Fill(account_id="bt", code="2330", side="賣", price=95.0, shares=500,
             fill_date=date(2026, 12, 16), fee=20.0, tax=100.0),
    ]
    positions = [Position(account_id="bt", code="2330", shares=500, avg_cost=100.0)]
    assert rpb._position_stops(fills, positions) == {"2330": 90.0}


def test_universe_version_records_mode_and_stock_pool_tag():
    """每筆 Order/Fill 都會記這個字串，之後才分得出某筆成交是哪一版股票池、
    哪個模式跑出來的。"""
    from performance import TRADING_RULES

    core_tag = rpb._universe_version("full_mtf", "core")
    assert TRADING_RULES["stock_pool"]["version_tag"] in core_tag
    assert "full_mtf" in core_tag

    # 換成中性股票池時不可以還掛著「核心持股」那個版本標記——那筆成交根本
    # 不是從核心持股清單來的，事後稽核會被誤導。
    liq_tag = rpb._universe_version("full_mtf", "liquidity")
    assert TRADING_RULES["stock_pool"]["version_tag"] not in liq_tag
    assert "liquidity" in liq_tag


# ------------------------------------------------------------------
# _replay()：逐日回放。這段原本寫在 run() 裡、沒有任何測試覆蓋，而「訊號日
# 就把未來成交計入持倉與現金」這個 bug 就長在這裡——抽出來才測得到。
# ------------------------------------------------------------------
import paper_engine as pe  # noqa: E402
from ledger_store import Account  # noqa: E402
from performance import COSTS, calc_fee  # noqa: E402


def _bt_account(**kwargs):
    defaults = dict(account_id="bt", label="回測", initial_capital=1_000_000.0,
                     max_position_pct=0.10, max_holdings_count=8, max_loss_pct=0.01)
    defaults.update(kwargs)
    return Account(**defaults)


def _lookup_from(rows):
    """rows: {code: {day: (prev_close, close)}}，跟 _price_lookup_from() 同樣
    接受 str 或 date（內部一律 str(d)[:10]）。"""
    def lookup(code, d):
        row = rows.get(code, {}).get(str(d)[:10])
        if row is None:
            return None
        return {"open": row[1], "close": row[1], "prev_close": row[0]}
    return lookup


def _signals_from(by_day):
    """by_day: {day: [SignalRow]}"""
    return lambda as_of: by_day.get(as_of, [])


def _buy(code="1111", close=100.0, stop=90.0):
    return pe.SignalRow(code=code, name=f"股{code}", signal="買進", close=close,
                         stop_loss=stop, avg_trade_value_20d=1e9)


def test_locked_buy_does_not_touch_cash_or_positions_until_it_fills():
    """訊號日漲停鎖死 → 那天不可能成交。在這之前 execute_orders() 吃的是
    整份交易日清單，會回傳一個**未來**的 fill_date，而呼叫端當場就扣現金、
    算進持倉——訊號日的淨值、部位上限、FIFO 全都含了一筆還沒發生的成交。"""
    days = ["2026-12-16", "2026-12-17", "2026-12-18"]
    rows = {"1111": {
        "2026-12-16": (90.91, 100.00),   # round(90.91*1.1, 2) == 100.00 -> 漲停鎖死
        "2026-12-17": (100.00, 109.99),  # 漲停價 110.00，沒鎖住 -> 這天才成交
        "2026-12-18": (109.99, 109.99),
    }}
    r = rpb._replay(days, _signals_from({"2026-12-16": [_buy()]}),
                     _lookup_from(rows), _bt_account(), 1_000_000.0, COSTS)

    assert [f.fill_date for f in r["fills"]] == [date(2026, 12, 17)]
    assert r["fills"][0].price == 109.99

    day0 = r["daily"][0]
    assert day0.cash == 1_000_000.0, "訊號日漲停鎖死，現金不該在這天就被扣"
    assert day0.positions_value == 0.0, "還沒成交，不該有持倉"

    cost = 109.99 * 1000
    day1 = r["daily"][1]
    assert day1.cash == pytest.approx(1_000_000.0 - cost - calc_fee(109.99, 1000))
    assert day1.positions_value == pytest.approx(cost)


def test_same_code_is_not_ordered_again_while_an_order_is_still_pending():
    """鎖住順延期間，訊號天天都還在。不擋的話每天都再下一張，解鎖那天
    一次成交好幾筆（部位會變成原本規劃的好幾倍）。"""
    days = ["2026-12-16", "2026-12-17", "2026-12-18"]
    rows = {"1111": {
        "2026-12-16": (90.91, 100.00),   # 鎖
        "2026-12-17": (100.00, 110.00),  # 鎖
        "2026-12-18": (110.00, 111.00),  # 解鎖
    }}
    signals = {d: [_buy(close=rows["1111"][d][1],
                         stop=rows["1111"][d][1] * 0.9)] for d in days}
    # 單檔部位上限放寬到 50%，否則「第二張單」會被部位上限擋掉，測不出
    # 在途委託有沒有被重複下
    r = rpb._replay(days, _signals_from(signals), _lookup_from(rows),
                     _bt_account(max_position_pct=0.50), 1_000_000.0, COSTS)

    assert len(r["fills"]) == 1, "同一檔在途委託沒成交前，不該再下第二張"
    assert r["skipped"].get("pending_order") == 2


def test_the_last_day_trades_are_in_the_final_equity():
    """期末淨值原本取自「當天交易**前**」的快照，等於整條曲線差一天、
    最後一天的成交完全沒算進去。要用每日淨值算回撤，這個時點必須先修對。"""
    days = ["2026-12-16", "2026-12-17"]
    rows = {"1111": {
        "2026-12-16": (99.00, 100.00),
        "2026-12-17": (100.00, 105.00),
    }}
    sell = pe.SignalRow(code="1111", name="股1111", signal="賣出減碼", close=105.0,
                         stop_loss=None, avg_trade_value_20d=1e9)
    r = rpb._replay(days, _signals_from({"2026-12-16": [_buy()], "2026-12-17": [sell]}),
                     _lookup_from(rows), _bt_account(), 1_000_000.0, COSTS)

    assert [f.side for f in r["fills"]] == ["買", "賣"]
    last = r["daily"][-1]
    assert last.positions_value == 0.0, "最後一天賣光了，期末淨值不該還掛著部位"
    assert last.total_equity == pytest.approx(last.cash)


def test_an_order_that_never_fills_is_counted_not_silently_dropped():
    """買單連續漲停鎖死超過順延上限 → 取消。在這之前沒有「取消」這回事
    （整份交易日清單餵進去，鎖幾天都會在未來某天成交），所以報告裡沒地方
    看得到這些單；現在會真的消失，要數出來。"""
    days = ["2026-12-16", "2026-12-17", "2026-12-18", "2026-12-21", "2026-12-22"]
    closes = [100.00, 110.00, 121.00, 133.10, 146.41]  # 連5根漲停（每根都是前收*1.1）
    prevs = [90.91] + closes[:-1]
    rows = {"1111": {d: (p, c) for d, p, c in zip(days, prevs, closes)}}

    r = rpb._replay(days, _signals_from({"2026-12-16": [_buy()]}),
                     _lookup_from(rows), _bt_account(), 1_000_000.0, COSTS)

    assert r["fills"] == []
    assert r["cancelled"] == 1
    assert r["pending_at_end"] == 0
    assert r["daily"][-1].total_equity == 1_000_000.0

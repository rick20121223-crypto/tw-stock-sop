"""試單部位套用它自己的三條出場條件（預設關）。

來源：2026-12-26 但丁老師聯合課程嘉澤（3533）案例。試單是左側小量探路，條件
一破就走、等更好價位再接回。在這之前 TRIAL_EXIT_CONDITIONS 只是一串顯示用文字，
沒有任何程式拿它去出場，回測測到的是「試單的進場點＋波段的出場紀律」。

用法：python3 -m pytest test_trial_exit.py -q
"""
import inspect
from datetime import date

import numpy as np
import pandas as pd
import pytest

import paper_engine as pe
import run_paper_backtest as rp
import sop_decision as sd
from ledger_store import Account, Order, _fill_to_row, _order_to_row, _row_to_fill, _row_to_order
from performance import COSTS, Fill, Position
from test_backtest_scenario_axes import _parse, _result


# ------------------------------------------------------------------
# 三條條件的判定（sop_decision.trial_exit_triggers）
# ------------------------------------------------------------------
def _day(close=100.0, open_=99.0, high=101.0, ma20=95.0, n=80, peaks=()):
    """平坦打底，只有最後一根由參數決定。peaks 是要做出轉折高點的 (位置, 高點)。"""
    df = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=n).astype(str).str[:10],
        # 高點微幅單調：完全平坦的話，那條水平線自己就會被判成整理平台
        "open": 100.0, "max": 101.0 - np.arange(n) * 0.001, "min": 99.0, "close": 100.0,
        "volume": 5000.0, "MA20": 95.0, "今開": 100.0,
    })
    for i, high_i in peaks:
        df.loc[i, "max"] = high_i
    last = df.index[-1]
    df.loc[last, ["close", "open", "今開", "max", "MA20"]] = [
        close, open_, open_, high, ma20]
    return df


# 同一價位碰過兩次 → 整理平台壓力約 110
_PLATFORM = ((40, 110.0), (55, 110.0))


def test_keys_line_up_with_the_displayed_conditions():
    """鍵跟顯示文字是同一份三條，數量對不上代表改了一邊忘了另一邊。"""
    assert len(sd.TRIAL_EXIT_KEYS) == len(sd.TRIAL_EXIT_CONDITIONS) == 3


def test_nothing_triggers_on_a_healthy_day():
    assert sd.trial_exit_triggers(_day(peaks=_PLATFORM), market_weak=True) == ()


def test_platform_triggers_when_the_high_tests_it_and_the_close_fails():
    df = _day(close=106.0, open_=105.0, high=109.5, peaks=_PLATFORM)

    assert sd.trial_exit_triggers(df, market_weak=False) == ("platform",)


def test_platform_does_not_trigger_when_the_close_gets_through():
    df = _day(close=112.0, open_=105.0, high=113.0, peaks=_PLATFORM)

    assert sd.trial_exit_triggers(df, market_weak=False) == ()


def test_platform_does_not_trigger_before_it_is_tested():
    """離平台還很遠＝還沒挑戰，不是「過不去」。"""
    df = _day(close=101.0, open_=100.0, high=102.0, peaks=_PLATFORM)

    assert sd.trial_exit_triggers(df, market_weak=False) == ()


def test_a_single_prior_high_is_not_a_platform():
    """單次前高不算整理平台，跟 platform_reject_ma_confirm 同一個取捨。"""
    df = _day(close=106.0, open_=105.0, high=109.5, peaks=((40, 110.0),))

    assert sd.trial_exit_triggers(df, market_weak=False) == ()


def test_open_triggers_when_the_close_is_below_todays_open():
    assert sd.trial_exit_triggers(_day(close=99.0, open_=100.0), market_weak=False) == ("open",)


def test_open_does_not_trigger_when_the_close_equals_the_open():
    """進場條件是收盤 >= 今開，平盤算站穩，兩邊要用同一條界線。"""
    assert sd.trial_exit_triggers(_day(close=100.0, open_=100.0), market_weak=False) == ()


def test_ma20_triggers_only_when_the_market_is_also_weak():
    df = _day(close=94.0, open_=93.0, ma20=95.0)

    assert sd.trial_exit_triggers(df, market_weak=True) == ("ma20",)
    assert sd.trial_exit_triggers(df, market_weak=False) == ()


def test_ma20_does_not_trigger_above_the_line_in_a_weak_market():
    assert sd.trial_exit_triggers(_day(close=96.0, open_=95.5, ma20=95.0), market_weak=True) == ()


def test_unknown_market_raises_instead_of_assuming_bullish():
    with pytest.raises(ValueError, match="大盤"):
        sd.trial_exit_triggers(_day(), market_weak=None)


# ------------------------------------------------------------------
# 大盤多空（收盤 < MA35 且 MA35 下彎）
# ------------------------------------------------------------------
def _index(closes, start="2026-01-01"):
    return pd.DataFrame({
        "date": pd.date_range(start, periods=len(closes)).astype(str).str[:10],
        "close": closes})


def test_market_weak_when_below_a_falling_ma35():
    df = _index(np.linspace(200, 100, 60))
    last = df["date"].iloc[-1]

    assert rp._market_weak_by_date(df, [last]) == {last: True}


def test_market_not_weak_when_rising():
    df = _index(np.linspace(100, 200, 60))
    last = df["date"].iloc[-1]

    assert rp._market_weak_by_date(df, [last]) == {last: False}


def test_market_not_weak_when_below_ma35_but_the_line_still_rises():
    """只成立一半不算偏弱：急跌一天，MA35 還在上揚。"""
    df = _index(list(np.linspace(100, 200, 59)) + [150.0])
    last = df["date"].iloc[-1]

    assert rp._market_weak_by_date(df, [last]) == {last: False}


def test_a_missing_trading_day_raises():
    """fetch_taiex_one_day 抓取失敗時回 None、那天就靜默不見。"""
    df = _index(np.linspace(200, 100, 60))
    gone = df["date"].iloc[-1]

    with pytest.raises(RuntimeError, match=gone):
        rp._market_weak_by_date(df.iloc[:-1], [gone])


def test_a_day_without_enough_warmup_raises():
    df = _index(np.linspace(200, 100, 60))
    early = df["date"].iloc[10]

    with pytest.raises(RuntimeError, match=early):
        rp._market_weak_by_date(df, [early])


def test_an_empty_index_raises():
    with pytest.raises(RuntimeError):
        rp._market_weak_by_date(pd.DataFrame(columns=["date", "close"]), ["2026-01-05"])


# ------------------------------------------------------------------
# 部位標記：帳本來回、試單與波段不互相汙染
# ------------------------------------------------------------------
def test_order_and_fill_markers_survive_the_ledger_round_trip():
    order = Order(account_id="a", code="1111", side="買", trial_entry=True)
    fill = Fill(account_id="a", code="1111", side="買", price=1.0, shares=1,
                fill_date=date(2026, 1, 5), fee=0.0, trial_entry=True)

    assert _row_to_order({k: str(v) for k, v in _order_to_row(order).items()}).trial_entry is True
    assert _row_to_fill({k: str(v) for k, v in _fill_to_row(fill).items()}).trial_entry is True


def test_old_ledger_rows_without_the_marker_are_not_trials():
    order = _order_to_row(Order(account_id="a", code="1111", side="買"))
    del order["trial_entry"]

    assert _row_to_order(order).trial_entry is False


def _fill(side, trial=False, shares=1000, day=5):
    return Fill(account_id="a", code="1111", side=side, price=1.0, shares=shares,
                fill_date=date(2026, 1, day), fee=0.0, trial_entry=trial)


@pytest.mark.parametrize("fills,expected", [
    ([_fill("買", True)], {"1111"}),
    ([_fill("買", False)], set()),
    # 試單之後補了波段買進 → 升級成波段部位
    ([_fill("買", True), _fill("買", False)], set()),
    # 波段部位後來又出現試單訊號加碼 → 仍是波段，不能被試單規則洗掉
    ([_fill("買", False), _fill("買", True)], set()),
    # 平倉後重新來過，舊部位的身分不跟著新部位
    ([_fill("買", False), _fill("賣"), _fill("買", True)], {"1111"}),
    ([_fill("買", True), _fill("賣")], set()),
])
def test_trial_codes_from_fills(fills, expected):
    assert rp._trial_codes(fills) == expected


# ------------------------------------------------------------------
# 下單
# ------------------------------------------------------------------
def _account():
    return Account(account_id="bt", label="回測", initial_capital=1_000_000.0,
                   max_position_pct=0.10, max_holdings_count=8, max_loss_pct=0.01)


def _row(signal="觀望", close=100.0, trial=False, exits=()):
    return pe.SignalRow(code="1111", name="股", signal=signal, close=close, stop_loss=90.0,
                        avg_trade_value_20d=9e9, trial_entry=trial, trial_exits=exits)


def _plan(row, trial_codes=None, stops=None, held=True):
    positions = [Position("bt", "1111", 100, 100.0)] if held else []
    return pe.plan_orders(date(2026, 1, 6), _account(), 1_000_000.0, 1_000_000.0,
                          positions, [row], position_stops=stops, trial_codes=trial_codes)


def test_trial_position_exits_when_a_condition_triggers():
    orders = _plan(_row(exits=("open",)), {"1111"}).orders

    assert [(o.side, o.requested_shares) for o in orders] == [("賣", 100)]
    assert orders[0].entry_reason == "試單出場(open)"


def test_wave_position_ignores_the_trial_conditions():
    assert _plan(_row(exits=("platform", "open", "ma20")), set()).orders == []


def test_switch_off_ignores_the_trial_conditions():
    """不傳 trial_codes＝開關關著＝舊行為。"""
    assert _plan(_row(exits=("open",))).orders == []


def test_trial_position_holds_when_nothing_triggers():
    assert _plan(_row(), {"1111"}).orders == []


@pytest.mark.parametrize("row,stops,reason", [
    (_row(close=89.0, exits=("open",)), {"1111": 90.0}, pe.STOP_EXIT_REASON),
    (_row(signal="賣出減碼", exits=("open",)), None, "賣出減碼"),
])
def test_exits_that_would_happen_anyway_keep_their_old_reason(row, stops, reason):
    """「試單出場」的筆數才會等於新規則真正多出來的出場。"""
    orders = _plan(row, {"1111"}, stops).orders

    assert [o.entry_reason for o in orders] == [reason]


def test_no_rebuy_on_the_day_a_trial_exits():
    """試單訊號會連續好幾天都在；同一天賣掉又買回只是白繳成本。"""
    plan = _plan(_row(signal="買進", trial=True, exits=("platform",)), {"1111"})

    assert [o.side for o in plan.orders] == ["賣"]
    assert [s["binding_constraint"] for s in plan.skipped] == ["trial_exit"]


def test_buy_order_carries_the_marker():
    assert _plan(_row(signal="買進", trial=True), held=False).orders[0].trial_entry is True
    assert _plan(_row(signal="買進"), held=False).orders[0].trial_entry is False


# ------------------------------------------------------------------
# 逐日回放：標記從委託一路走到部位
# ------------------------------------------------------------------
def _replay(trial, **kwargs):
    days = ["2026-01-05", "2026-01-06"]
    by_day = {days[0]: [_row(signal="買進", trial=trial)], days[1]: [_row(exits=("open",))]}

    def lookup(code, d):
        return {"open": 100.0, "close": 100.0, "prev_close": 100.0}

    return rp._replay(days, lambda d: by_day[d], lookup, _account(), 1_000_000.0, COSTS, **kwargs)


def test_replay_exits_a_trial_the_next_day():
    r = _replay(True, trial_exit=True)

    assert [f.side for f in r["fills"]] == ["買", "賣"]
    assert r["exit_reasons"] == {"試單出場(open)": 1}


def test_replay_leaves_a_wave_position_alone():
    assert [f.side for f in _replay(False, trial_exit=True)["fills"]] == ["買"]


def test_replay_default_is_off():
    assert [f.side for f in _replay(True)["fills"]] == ["買"]


# ------------------------------------------------------------------
# CLI 與輸出檔名
# ------------------------------------------------------------------
def test_trial_exit_defaults_to_off():
    assert _parse(["--mode", "long_only"]).trial_exit is None
    assert rp._trial_exit_keys(None) == ()
    assert inspect.signature(rp.run).parameters["trial_exit"].default == ()


def test_trial_exit_parses_all_and_single_conditions():
    assert rp._trial_exit_keys("all") == sd.TRIAL_EXIT_KEYS
    assert rp._trial_exit_keys("ma20,open") == ("open", "ma20")


@pytest.mark.parametrize("bad", ["", "nope", "open,,ma20"])
def test_trial_exit_rejects_unknown_conditions(bad):
    with pytest.raises(ValueError, match="--trial-exit"):
        rp._trial_exit_keys(bad)


def test_run_refuses_trial_exit_without_market_data():
    """ctx 沒載大盤就開試單出場，條件③會永遠不成立。"""
    with pytest.raises(ValueError, match="大盤"):
        rp.run("long_only", "", None, None, None, 0.0, 1e6,
               ctx={"market_weak": None}, trial_exit=("ma20",))


def test_output_tag_separates_trial_exit_runs():
    plain = rp._output_tag(_result())

    assert rp._output_tag(_result(trial_exit=())) == plain
    assert rp._output_tag(_result(trial_exit=("open",))) != plain
    assert rp._output_tag(_result(trial_exit=("open",))) != rp._output_tag(
        _result(trial_exit=("open", "ma20")))

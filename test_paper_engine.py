"""paper_engine：訊號 → 委託 → 成交這條線。

這支測試的重點不是「數字算對了沒」（那是 position_sizing / fill_rules /
performance 各自的測試在管），是**這條線真的接上了既有模組、而且只有一條**。
回測跟之後的每日紙上交易共用這個模組，各寫一套的話回測驗證的規則會跟實際
執行的規則分岔。

不打任何 API、不碰任何帳本檔案。
"""
from datetime import date

import pandas as pd
import pytest

import paper_engine as pe
from ledger_store import Account
from performance import Position


def _account(**kwargs):
    defaults = dict(account_id="bt", label="回測", initial_capital=1_000_000.0,
                     max_position_pct=0.10, max_holdings_count=8, max_loss_pct=0.01)
    defaults.update(kwargs)
    return Account(**defaults)


def _signal(code="2330", signal="買進", close=100.0, stop_loss=90.0, turnover=1e9):
    return pe.SignalRow(code=code, name=f"股{code}", signal=signal, close=close,
                         stop_loss=stop_loss, avg_trade_value_20d=turnover)


def _lookup(prices):
    def _f(code, d):
        return prices.get((code, d))
    return _f


# ------------------------------------------------------------------
# 停損價：查 sop_rules.yaml 的表，不是程式裡寫死
# ------------------------------------------------------------------
def _df_with_mas(**values):
    row = {"date": ["2026-12-18"], "close": [100.0]}
    row.update({k: [v] for k, v in values.items()})
    return pd.DataFrame(row)


def test_stop_loss_uses_the_default_ma_from_sop_rules():
    cfg = pe._STOP_LOSS_MA["日"]
    df = _df_with_mas(MA5=98.0, MA35=92.0, MA120=85.0)
    expected = {"MA5": 98.0, "MA35": 92.0, "MA120": 85.0}[cfg["default"]]
    assert pe.stop_loss_price(df) == expected


def test_stop_loss_scenarios_pick_different_lines():
    """三條情境要真的指到不同的線——這是整個敏感度對照的前提。"""
    df = _df_with_mas(MA5=98.0, MA35=92.0, MA120=85.0)
    got = {s: pe.stop_loss_price(df, scenario=s) for s in pe._STOP_LOSS_MA["日"]["scenarios"]}
    assert len(set(got.values())) == len(got), f"情境指到同一條線了：{got}"


def test_unknown_stop_loss_scenario_raises():
    """跟 fill_rules 對未知成交模式同一個態度：不靜默套 default。"""
    with pytest.raises(ValueError, match="停損情境"):
        pe.stop_loss_price(_df_with_mas(MA35=92.0), scenario="MA20")


def test_stop_loss_is_none_when_ma_not_warmed_up():
    """均線還是 NaN 時回 None，讓 calc_position_size 去拒絕核准——不要在
    這裡補一個猜的數字。"""
    df = _df_with_mas(MA5=float("nan"), MA35=float("nan"), MA120=float("nan"))
    assert pe.stop_loss_price(df) is None


# ------------------------------------------------------------------
# plan_orders
# ------------------------------------------------------------------
def test_buy_signal_becomes_an_order_sized_by_position_sizing():
    plan = pe.plan_orders(date(2026, 12, 18), _account(), equity=1_000_000.0,
                           cash=1_000_000.0, positions=[], signals=[_signal()])
    assert len(plan.orders) == 1
    order = plan.orders[0]
    assert order.side == "買"
    assert order.planned_stop_loss == 90.0
    # 單筆最大虧損1% = 10000元，風險10元/股 -> 1000股（這裡是確認「真的走了
    # position_sizing 的風險反推」，不是另外算一套）
    assert order.requested_shares == 1000
    assert order.priority_rank == 1


def test_no_stop_loss_means_no_order_and_a_recorded_reason():
    """沒有有效停損價就不該有委託單——而且要留下原因，不是靜默消失。"""
    plan = pe.plan_orders(date(2026, 12, 18), _account(), equity=1_000_000.0,
                           cash=1_000_000.0, positions=[],
                           signals=[_signal(stop_loss=None)])
    assert plan.orders == []
    assert len(plan.skipped) == 1
    assert plan.skipped[0]["binding_constraint"] == "invalid_stop_loss"


def test_stop_too_close_is_skipped_using_the_configured_minimum():
    """最小停損距離不是寫死在 plan_orders 裡，是從 trading_rules.yaml 的
    risk_guard.min_stop_distance_pct 讀出來傳給 position_sizing（跟 lot_mode
    同一個做法：純函式不讀 yaml，設定由引擎注入）。

    100.0 進場、99.7 停損＝0.3%，低於設定檔的 0.5%。"""
    from performance import TRADING_RULES

    assert TRADING_RULES["risk_guard"]["min_stop_distance_pct"] == 0.005
    plan = pe.plan_orders(date(2026, 12, 18), _account(), equity=1_000_000.0,
                           cash=1_000_000.0, positions=[],
                           signals=[_signal(close=100.0, stop_loss=99.7)])
    assert plan.orders == []
    assert len(plan.skipped) == 1
    assert plan.skipped[0]["binding_constraint"] == "stop_too_close"


def test_minimum_stop_distance_can_be_overridden_per_call():
    """設定檔是預設值，呼叫端仍可覆寫（敏感度分析要掃這個值時需要）。"""
    plan = pe.plan_orders(date(2026, 12, 18), _account(), equity=1_000_000.0,
                           cash=1_000_000.0, positions=[],
                           signals=[_signal(close=100.0, stop_loss=99.7)],
                           min_stop_distance_pct=0.001)
    assert len(plan.orders) == 1


def test_watch_signal_produces_nothing():
    plan = pe.plan_orders(date(2026, 12, 18), _account(), equity=1_000_000.0,
                           cash=1_000_000.0, positions=[],
                           signals=[_signal(signal="觀望")])
    assert plan.orders == [] and plan.skipped == []


def test_sell_signal_exits_the_whole_position():
    """見模組 docstring 簡化①：yaml 裡沒有減碼比例規則，全出是唯一不用編
    數字的選擇。"""
    positions = [Position(account_id="bt", code="2330", shares=3000, avg_cost=95.0)]
    plan = pe.plan_orders(date(2026, 12, 18), _account(), equity=1_000_000.0,
                           cash=0.0, positions=positions,
                           signals=[_signal(signal="賣出減碼")])
    assert len(plan.orders) == 1
    assert plan.orders[0].side == "賣"
    assert plan.orders[0].requested_shares == 3000


class TestStopLossExit:
    """收盤跌破停損價就出場。

    這條在 2026-12-20 之前**不存在**——引擎只有「SOP 說賣出減碼」一種出場，
    但 calc_position_size() 是假設你會在停損價出場才算得出股數的。那個
    「單筆最大虧損 1% 淨值」的保證因此是虛構的：實測 17% 的交易虧損超過
    1R、3 筆超過 5R、最大回撤 33%。
    """

    def _plan(self, close, stop, signal="觀望", shares=1000):
        positions = [Position(account_id="bt", code="2330", shares=shares, avg_cost=100.0)]
        return pe.plan_orders(
            date(2026, 12, 18), _account(), equity=1_000_000.0, cash=0.0,
            positions=positions,
            signals=[_signal(signal=signal, close=close)],
            position_stops={"2330": stop})

    def test_close_below_stop_exits_everything(self):
        plan = self._plan(close=89.0, stop=90.0, shares=3000)
        assert len(plan.orders) == 1
        assert plan.orders[0].side == "賣"
        assert plan.orders[0].requested_shares == 3000
        assert plan.orders[0].entry_reason == pe.STOP_EXIT_REASON

    def test_close_exactly_at_the_stop_exits(self):
        """停損價是防守線，踩在線上就算破——比「嚴格小於」保守一格。"""
        assert self._plan(close=90.0, stop=90.0).orders[0].entry_reason == pe.STOP_EXIT_REASON

    def test_close_above_the_stop_does_not_exit(self):
        assert self._plan(close=91.0, stop=90.0).orders == []

    def test_no_stop_recorded_means_no_stop_exit(self):
        """沒帶 position_stops 時＝2026-12-20 之前的行為，只有訊號會出場。"""
        positions = [Position(account_id="bt", code="2330", shares=1000, avg_cost=100.0)]
        plan = pe.plan_orders(date(2026, 12, 18), _account(), 1_000_000.0, 0.0,
                               positions, [_signal(signal="觀望", close=1.0)])
        assert plan.orders == []

    def test_stop_hit_and_sell_signal_on_the_same_day_emits_one_order(self):
        """兩個條件同一天都成立時只能有一張單——動作與價格完全一樣，下兩張
        會賣掉兩倍股數（而且第二張會在 FIFO 配對時變成超賣）。"""
        plan = self._plan(close=89.0, stop=90.0, signal="賣出減碼")
        assert len(plan.orders) == 1

    def test_stop_exit_takes_precedence_in_the_recorded_reason(self):
        """理由記「停損出場」而不是「賣出減碼」：風險控制的優先序高於結構
        判讀，而且事後要分得出一筆出場到底是哪一種。"""
        order = self._plan(close=89.0, stop=90.0, signal="賣出減碼").orders[0]
        assert order.entry_reason == pe.STOP_EXIT_REASON
        assert "跌破停損價" in order.entry_reason_detail

    def test_stop_on_a_code_not_held_does_nothing(self):
        plan = pe.plan_orders(date(2026, 12, 18), _account(), 1_000_000.0, 1_000_000.0,
                               [], [_signal(signal="觀望", close=1.0)],
                               position_stops={"2330": 90.0})
        assert plan.orders == []

    def test_stop_exit_reason_reaches_the_fill(self):
        """Fill.exit_reason 要帶著它，不然報告分不出出場原因的組成。"""
        d0 = date(2026, 12, 18)
        plan = self._plan(close=89.0, stop=90.0)
        prices = {("2330", d0): {"open": 89.5, "close": 89.0, "prev_close": 95.0}}
        fills = pe.execute_orders(plan.orders, [d0], _lookup(prices))
        assert fills[0].exit_reason == pe.STOP_EXIT_REASON


def test_sell_signal_without_holding_produces_nothing():
    """沒持股就沒東西可賣，不該生出一張放空單。"""
    plan = pe.plan_orders(date(2026, 12, 18), _account(), equity=1_000_000.0,
                           cash=0.0, positions=[], signals=[_signal(signal="賣出減碼")])
    assert plan.orders == []


def test_cash_is_consumed_across_same_day_candidates():
    """同一天多筆買訊時，現金要邊配邊扣。每筆都用同一個餘額試算的話，加起來
    會超買——這是「同日多訊號」最容易寫錯的地方。"""
    signals = [_signal(code=str(2330 + i), turnover=1e9 - i) for i in range(5)]
    plan = pe.plan_orders(date(2026, 12, 18), _account(max_loss_pct=1.0),
                           equity=1_000_000.0, cash=250_000.0,
                           positions=[], signals=signals)
    spent = sum(o.requested_shares * 100.0 for o in plan.orders)
    assert spent <= 250_000.0, f"超買了：花掉 {spent}，現金只有 250000"
    assert plan.orders, "不該一張都配不出來"


def test_holdings_count_cap_is_consumed_across_same_day_candidates():
    signals = [_signal(code=str(2330 + i), turnover=1e9 - i) for i in range(5)]
    plan = pe.plan_orders(date(2026, 12, 18), _account(max_holdings_count=2),
                           equity=1_000_000.0, cash=1_000_000.0,
                           positions=[], signals=signals)
    assert len(plan.orders) == 2


def test_add_on_signal_is_not_blocked_by_the_holdings_cap():
    """加碼是往既有部位加，不會多占一個空位——持股檔數已滿時仍應放行。
    （持股刻意只有200股=2萬，單檔上限10萬還有空間，才測得到「檔數」這項）"""
    positions = [Position(account_id="bt", code=str(2330 + i), shares=200, avg_cost=90.0)
                 for i in range(2)]
    plan = pe.plan_orders(date(2026, 12, 18), _account(max_holdings_count=2),
                           equity=1_000_000.0, cash=1_000_000.0, positions=positions,
                           signals=[_signal(code="2330", signal="加碼")])
    assert len(plan.orders) == 1, "檔數已滿但這是加碼，不該被擋"


def test_add_on_is_capped_by_the_total_position_not_the_single_order():
    """單檔部位上限管的是「加完之後的總部位」。

    這是 2026-12-19 第一次真的跑回測時抓到的 bug：2303 被加碼19次、累計買進
    230萬，而帳戶只有100萬——因為上限只檢查「這一筆」。沒有這個測試的話，
    回測會在多頭行情裡因為過度集中而長出一條漂亮但假的淨值曲線。
    """
    account = _account()              # 單檔上限 10% -> 100,000 元
    # 已持有 800股 x 100元 = 80,000 -> 還剩 20,000 -> 最多再加 200 股
    positions = [Position(account_id="bt", code="2330", shares=800, avg_cost=100.0)]
    plan = pe.plan_orders(date(2026, 12, 18), account, equity=1_000_000.0,
                           cash=1_000_000.0, positions=positions,
                           signals=[_signal(code="2330", signal="加碼")])
    assert len(plan.orders) == 1
    assert plan.orders[0].requested_shares == 200, (
        f"加完之後不該超過單檔上限，實際又買了 {plan.orders[0].requested_shares} 股")


def test_add_on_is_refused_once_the_position_cap_is_full():
    account = _account()
    positions = [Position(account_id="bt", code="2330", shares=1000, avg_cost=100.0)]
    plan = pe.plan_orders(date(2026, 12, 18), account, equity=1_000_000.0,
                           cash=1_000_000.0, positions=positions,
                           signals=[_signal(code="2330", signal="加碼")])
    assert plan.orders == []
    assert plan.skipped[0]["binding_constraint"] == "position_cap"


def test_illiquid_buy_is_skipped_with_a_recorded_reason():
    """20日均成交值低於門檻就不買。自選核心持股看不出差別（都是大型股），
    換成流動性前N名的中性股票池時這條才會真的擋到東西。"""
    plan = pe.plan_orders(date(2026, 12, 18), _account(), equity=1_000_000.0,
                           cash=1_000_000.0, positions=[],
                           signals=[_signal(turnover=pe._MIN_AVG_TRADE_VALUE - 1)])
    assert plan.orders == []
    assert plan.skipped[0]["binding_constraint"] == "liquidity"


def test_exactly_at_the_threshold_is_allowed():
    plan = pe.plan_orders(date(2026, 12, 18), _account(), equity=1_000_000.0,
                           cash=1_000_000.0, positions=[],
                           signals=[_signal(turnover=pe._MIN_AVG_TRADE_VALUE)])
    assert len(plan.orders) == 1


def test_illiquid_holding_can_still_be_sold():
    """流動性門檻只擋買進。已持有的部位變得沒量時還是得讓它出場——出不掉是
    fill_rules 那層的事，不是在這裡把它變成不准賣。"""
    positions = [Position(account_id="bt", code="2330", shares=1000, avg_cost=95.0)]
    plan = pe.plan_orders(date(2026, 12, 18), _account(), equity=1_000_000.0,
                           cash=0.0, positions=positions,
                           signals=[_signal(signal="賣出減碼", turnover=0.0)])
    assert len(plan.orders) == 1 and plan.orders[0].side == "賣"


def test_liquidity_threshold_comes_from_trading_rules_yaml():
    from pathlib import Path as _Path

    import yaml

    rules = yaml.safe_load(
        (_Path(__file__).parent / "trading_rules.yaml").read_text(encoding="utf-8"))
    assert pe._MIN_AVG_TRADE_VALUE == rules["liquidity"]["min_avg_trade_value_20d"]


def test_priority_order_follows_trading_rules_yaml():
    """排序依據來自 trading_rules.yaml 的 priority，不是程式裡寫死。"""
    signals = [_signal(code="1111", turnover=1e8), _signal(code="2222", turnover=9e9)]
    plan = pe.plan_orders(date(2026, 12, 18), _account(max_holdings_count=1),
                           equity=1_000_000.0, cash=1_000_000.0,
                           positions=[], signals=signals)
    assert [o.code for o in plan.orders] == ["2222"], "成交量大的應該排前面"


def test_lot_mode_defaults_to_paper_trading_yaml():
    """整張/零股處理也走設定檔，不在引擎裡寫死（position_sizing 的 docstring
    就要求呼叫端從 paper_trading.yaml 讀出來傳進去）。

    參數刻意調成「風險反推」是綁定限制、而且結果不是1000的倍數：單檔上限
    放寬到50%（=5000股）讓它不成為綁定限制，風險限制 10000元 / 7元每股
    = 1428股，才測得出零股處理。
    """
    from performance import PAPER_TRADING
    assert PAPER_TRADING["lot_handling"]["mode"] in ("odd_lot", "skip")

    plan = pe.plan_orders(date(2026, 12, 18), _account(max_position_pct=0.5),
                           equity=1_000_000.0, cash=1_000_000.0, positions=[],
                           signals=[_signal(close=100.0, stop_loss=93.0)])
    shares = plan.orders[0].requested_shares
    if PAPER_TRADING["lot_handling"]["mode"] == "odd_lot":
        assert shares == 1428, f"odd_lot 應該保留零股股數，實際 {shares}"
    else:
        assert shares == 1000, f"skip 應該捨去到整張，實際 {shares}"


# ------------------------------------------------------------------
# execute_orders
# ------------------------------------------------------------------
def test_filled_order_becomes_a_fill_with_fee_and_tax():
    d0 = date(2026, 12, 18)
    plan = pe.plan_orders(d0, _account(), equity=1_000_000.0, cash=1_000_000.0,
                           positions=[], signals=[_signal()])
    prices = {("2330", d0): {"open": 99.0, "close": 100.0, "prev_close": 98.0}}

    fills = pe.execute_orders(plan.orders, [d0], _lookup(prices))

    assert len(fills) == 1
    fill = fills[0]
    assert fill.side == "買"
    assert fill.price == 100.0, "盤後定價應該用訊號當天收盤價"
    assert fill.fee > 0, "手續費沒算進去"
    assert fill.tax == 0.0, "買進不收證交稅"
    assert fill.planned_stop_loss == 90.0, "停損價要帶進 Fill 才算得出 R 倍數"
    assert plan.orders[0].status == "filled"


def test_sell_fill_charges_securities_tax():
    d0 = date(2026, 12, 18)
    positions = [Position(account_id="bt", code="2330", shares=1000, avg_cost=95.0)]
    plan = pe.plan_orders(d0, _account(), equity=1_000_000.0, cash=0.0,
                           positions=positions, signals=[_signal(signal="賣出減碼")])
    prices = {("2330", d0): {"open": 99.0, "close": 100.0, "prev_close": 98.0}}

    fills = pe.execute_orders(plan.orders, [d0], _lookup(prices))
    assert fills[0].tax > 0, "賣出要收證交稅"
    assert fills[0].exit_reason == "賣出減碼"


def test_etf_gets_the_etf_tax_rate():
    """00開頭視為ETF，稅率0.1%不是0.3%。"""
    d0 = date(2026, 12, 18)
    positions = [Position(account_id="bt", code="0050", shares=1000, avg_cost=95.0)]
    plan = pe.plan_orders(d0, _account(), equity=1_000_000.0, cash=0.0,
                           positions=positions,
                           signals=[_signal(code="0050", signal="賣出減碼")])
    prices = {("0050", d0): {"open": 99.0, "close": 100.0, "prev_close": 98.0}}

    etf_tax = pe.execute_orders(plan.orders, [d0], _lookup(prices))[0].tax
    from performance import COSTS
    expected = int(100.0 * 1000 * COSTS["securities_tax"]["etf_rate"])
    assert etf_tax == expected


def test_unfilled_order_records_why_instead_of_vanishing():
    """漲停鎖死被取消的單要留下 status/defer_reason，之後才稽核得出
    「為什麼那天沒進場」。"""
    dates = [date(2026, 12, 14 + i) for i in range(5)]
    plan = pe.plan_orders(dates[0], _account(), equity=1_000_000.0, cash=1_000_000.0,
                           positions=[], signals=[_signal()])
    prices = {}
    prev = 98.0
    for d in dates:
        close = round(prev * 1.1, 2)      # 每天都鎖漲停
        prices[("2330", d)] = {"open": close, "close": close, "prev_close": prev}
        prev = close

    fills = pe.execute_orders(plan.orders, dates, _lookup(prices))
    assert fills == []
    assert plan.orders[0].status == "cancelled"
    assert plan.orders[0].defer_reason == "漲停"


def test_slippage_scenario_is_passed_in_not_read_from_the_config_file():
    """滑價情境（0 / 0.1% / 0.3%）是執行時傳進來的，不是去改 trading_costs.yaml
    ——那份設定檔 commit 進 repo 的值維持 0（見該檔註解）。"""
    import copy

    from performance import COSTS

    d0 = date(2026, 12, 18)
    prices = {("2330", d0): {"open": 99.0, "close": 100.0, "prev_close": 98.0}}

    stressed = copy.deepcopy(COSTS)
    stressed["slippage"]["pct"] = 0.003

    plan_base = pe.plan_orders(d0, _account(), 1_000_000.0, 1_000_000.0, [], [_signal()])
    plan_slip = pe.plan_orders(d0, _account(), 1_000_000.0, 1_000_000.0, [], [_signal()])

    base = pe.execute_orders(plan_base.orders, [d0], _lookup(prices))[0]
    slipped = pe.execute_orders(plan_slip.orders, [d0], _lookup(prices), costs=stressed)[0]

    assert base.slippage_amount == 0.0
    assert slipped.slippage_amount > 0
    assert slipped.price > base.price, "買單的滑價要往上調（更貴地買進）"
    assert COSTS["slippage"]["pct"] == 0.0, "不可以改到全域設定"


def test_fill_mode_can_be_overridden_for_sensitivity_comparison():
    """同一批訊號跑兩種成交模式做對照，是 trading_costs.yaml 註解裡指定的
    「要訂滑價數值就去實測」那條路徑。"""
    d0, d1 = date(2026, 12, 18), date(2026, 12, 19)
    prices = {
        ("2330", d0): {"open": 99.0, "close": 100.0, "prev_close": 98.0},
        ("2330", d1): {"open": 103.0, "close": 104.0, "prev_close": 100.0},
    }
    plan_a = pe.plan_orders(d0, _account(), 1_000_000.0, 1_000_000.0, [], [_signal()])
    plan_b = pe.plan_orders(d0, _account(), 1_000_000.0, 1_000_000.0, [], [_signal()])

    after_hours = pe.execute_orders(plan_a.orders, [d0, d1], _lookup(prices))[0]
    next_open = pe.execute_orders(plan_b.orders, [d0, d1], _lookup(prices),
                                   fill_mode="next_day_open")[0]

    assert after_hours.price == 100.0 and after_hours.fill_date == d0
    assert next_open.price == 103.0 and next_open.fill_date == d1


def test_engine_imports_without_streamlit():
    """回測與每日排程都是無頭環境。ledger_store 的延遲 import 就是為了這個，
    有人把它改回模組最上層 import 時這裡會紅。"""
    import subprocess
    import sys
    from pathlib import Path

    code = ("import sys; import paper_engine; "
            "assert 'streamlit' not in sys.modules, 'paper_engine 把 streamlit 拖進來了'")
    out = subprocess.run([sys.executable, "-c", code],
                          cwd=Path(__file__).parent, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


# ------------------------------------------------------------------
# 在途委託：同一檔已經有一張沒成交的單時，不要再下第二張
# （漲停/跌停順延期間訊號天天都在，不擋的話買單會重複下、賣單會超賣）
# ------------------------------------------------------------------

def test_pending_buy_blocks_a_second_order_for_the_same_code():
    plan = pe.plan_orders(date(2026, 12, 17), _account(), 1_000_000.0, 1_000_000.0,
                           [], [_signal()], pending_codes={"2330"})

    assert plan.orders == []
    assert [s["binding_constraint"] for s in plan.skipped] == ["pending_order"]


def test_pending_sell_is_not_ordered_again_while_it_waits():
    """跌停鎖住的賣單順延期間，部位還在、賣訊也還在。再下一張的話
    FIFO 配對會變成賣掉兩倍股數（超賣）。"""
    positions = [Position(account_id="bt", code="2330", shares=1000, avg_cost=100.0)]
    plan = pe.plan_orders(date(2026, 12, 17), _account(), 1_000_000.0, 500_000.0,
                           positions, [_signal(signal="賣出減碼")],
                           pending_codes={"2330"})

    assert plan.orders == []


def test_pending_order_on_another_code_does_not_block_this_one():
    plan = pe.plan_orders(date(2026, 12, 17), _account(), 1_000_000.0, 1_000_000.0,
                           [], [_signal()], pending_codes={"9999"})

    assert [o.code for o in plan.orders] == ["2330"]

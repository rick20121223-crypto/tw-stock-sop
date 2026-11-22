"""W3 補強測試：performance.py 的四種情境
1. 單筆進出  2. 分批進出  3. 含成本（手續費、證交稅、滑價）  4. 沒有停損價

成本一律用本檔的 TEST_COSTS 明確傳入，不依賴 trading_costs.yaml 的實際數值，
所以之後調整費率不會讓這些測試壞掉。所有預期值都附手算過程。
"""
from datetime import date

import pytest

import performance as p
from performance import Fill, calc_fee, calc_sell_tax, apply_slippage, match_fifo, \
    compute_positions, compute_stats

TEST_COSTS = {
    "brokerage_fee": {"legal_rate": 0.001425, "discount": 0.65,
                      "min_fee_round_lot": 20, "min_fee_odd_lot": 1},
    "securities_tax": {"stock_rate": 0.003, "etf_rate": 0.001,
                       "day_trade_rate": 0.0015,
                       "day_trade_discount_expires": "2027-12-31"},
    "slippage": {"pct": 0.0},
}

_seq = 0


def mk(side, price, shares, d, *, fee=0.0, tax=0.0, stop=None, source="system",
       code="2330", account="A", **kw):
    """建一筆Fill；id 唯一（_finalize_round_trip 依 id 去重算 fee/tax）。"""
    global _seq
    _seq += 1
    return Fill(account_id=account, code=code, side=side, price=price, shares=shares,
                fill_date=d, fee=fee, tax=tax, planned_stop_loss=stop, source=source,
                id=f"f{_seq}", **kw)


# ───────────────────────── 1. 單筆進出 ─────────────────────────

def test_single_round_trip_with_costs():
    # 買1000@100：fee=floor(100000*0.001425*0.65)=floor(92.625)=92
    # 賣1000@110：fee=floor(110000*0.001425*0.65)=floor(101.89)=101，tax=floor(110000*0.003)=330
    b = mk("買", 100, 1000, date(2026, 12, 1), fee=calc_fee(100, 1000, TEST_COSTS))
    s = mk("賣", 110, 1000, date(2026, 12, 8),
           fee=calc_fee(110, 1000, TEST_COSTS),
           tax=calc_sell_tax(110, 1000, False, False, TEST_COSTS, date(2026, 12, 8)))
    assert (b.fee, s.fee, s.tax) == (92, 101, 330)

    [t] = match_fifo([b, s])
    assert t.shares == 1000
    assert t.avg_entry_price == 100 and t.avg_exit_price == 110
    assert t.gross_pnl == 10000
    assert t.buy_cost == 92 and t.sell_cost == 101 + 330
    assert t.net_pnl == 10000 - 92 - 431 == 9477
    assert t.holding_days == 7
    assert t.entry_date == date(2026, 12, 1) and t.exit_date == date(2026, 12, 8)


def test_single_losing_trade():
    b = mk("買", 100, 1000, date(2026, 12, 1), fee=92)
    s = mk("賣", 90, 1000, date(2026, 12, 3), fee=80, tax=270)
    [t] = match_fifo([b, s])
    assert t.gross_pnl == -10000
    assert t.net_pnl == -10000 - 92 - 80 - 270 == -10442


def test_open_position_is_not_a_closed_trade():
    b = mk("買", 100, 1000, date(2026, 12, 1), fee=92)
    assert match_fifo([b]) == []
    [pos] = compute_positions([b])
    assert (pos.shares, pos.avg_cost) == (1000, 100)


def test_full_close_leaves_no_position():
    fills = [mk("買", 100, 1000, date(2026, 12, 1)), mk("賣", 105, 1000, date(2026, 12, 2))]
    assert compute_positions(fills) == []


# ───────────────────────── 2. 分批進出 ─────────────────────────

def _scaled_fills(stop=None):
    """買1000@100(12/1)、買1000@110(12/2)；賣1500@120(12/5)、賣500@90(12/8)。
    FIFO：賣1500 = 第1批1000 + 第2批500；賣500 = 第2批剩下500。"""
    return [
        mk("買", 100, 1000, date(2026, 12, 1), fee=92, stop=stop),
        mk("買", 110, 1000, date(2026, 12, 2), fee=101, stop=stop),
        mk("賣", 120, 1500, date(2026, 12, 5), fee=150, tax=540),
        mk("賣", 90, 500, date(2026, 12, 8), fee=40, tax=135),
    ]


def test_scale_in_scale_out_is_one_round_trip():
    trades = match_fifo(_scaled_fills())
    assert len(trades) == 1  # 全部平倉前都算同一輪


def test_scale_in_scale_out_numbers():
    [t] = match_fifo(_scaled_fills())
    assert t.shares == 2000
    assert t.avg_entry_price == 105                       # (1000*100+1000*110)/2000
    assert t.avg_exit_price == 112.5                      # (1500*120+500*90)/2000
    assert t.gross_pnl == 225000 - 210000 == 15000        # 賣 180000+45000，買 100000+110000
    # 每筆原始成交的 fee/tax 只算一次，即使賣1500被拆成兩個FIFO片段
    assert t.buy_cost == 92 + 101
    assert t.sell_cost == (150 + 540) + (40 + 135)
    assert t.net_pnl == 15000 - 193 - 865 == 13942
    assert t.entry_date == date(2026, 12, 1) and t.exit_date == date(2026, 12, 8)
    assert t.holding_days == 7


def test_partial_exit_keeps_remaining_position_and_cost():
    # 只賣掉1500：剩第2批500股，成本 110
    fills = _scaled_fills()[:3]
    assert match_fifo(fills) == []                        # 還沒完全平倉
    [pos] = compute_positions(fills)
    assert (pos.shares, pos.avg_cost) == (500, 110)


def test_partial_entry_weighted_avg_cost():
    fills = [mk("買", 100, 1000, date(2026, 12, 1)), mk("買", 110, 2000, date(2026, 12, 2))]
    [pos] = compute_positions(fills)
    assert pos.shares == 3000
    assert pos.avg_cost == pytest.approx((100 * 1000 + 110 * 2000) / 3000)


def test_second_round_after_full_close_is_separate_trade():
    fills = [
        mk("買", 100, 1000, date(2026, 12, 1)), mk("賣", 110, 1000, date(2026, 12, 2)),
        mk("買", 200, 1000, date(2026, 12, 3)), mk("賣", 190, 1000, date(2026, 12, 4)),
    ]
    t1, t2 = sorted(match_fifo(fills), key=lambda t: t.entry_date)
    assert t1.gross_pnl == 10000 and t2.gross_pnl == -10000


def test_accounts_and_codes_are_independent():
    fills = [
        mk("買", 100, 1000, date(2026, 12, 1), account="A"),
        mk("買", 100, 1000, date(2026, 12, 1), account="B"),
        mk("賣", 110, 1000, date(2026, 12, 2), account="A"),
    ]
    [t] = match_fifo(fills)            # B 還沒賣，不會被A的賣單吃掉
    assert t.account_id == "A"
    assert [(x.account_id, x.shares) for x in compute_positions(fills)] == [("B", 1000)]


def test_same_day_buy_then_sell_keeps_input_order():
    # 當沖：同一天買賣，靠輸入順序而不是 id 決定先後
    fills = [mk("買", 100, 1000, date(2026, 12, 1), is_day_trade=True),
             mk("賣", 101, 1000, date(2026, 12, 1), is_day_trade=True)]
    [t] = match_fifo(fills)
    assert t.is_day_trade is True and t.holding_days == 0 and t.gross_pnl == 1000


def test_oversell_raises():
    with pytest.raises(ValueError, match="賣出股數超過"):
        match_fifo([mk("買", 100, 1000, date(2026, 12, 1)),
                    mk("賣", 100, 2000, date(2026, 12, 2))])


def test_sell_without_any_buy_raises():
    with pytest.raises(ValueError):
        match_fifo([mk("賣", 100, 1000, date(2026, 12, 2))])


def test_unknown_side_raises():
    with pytest.raises(ValueError, match="未知的買賣方向"):
        match_fifo([mk("買", 100, 1000, date(2026, 12, 1)),
                    mk("放空", 100, 1000, date(2026, 12, 2))])


def test_mixed_source_in_one_round_raises():
    with pytest.raises(ValueError, match="system與manual"):
        match_fifo([mk("買", 100, 1000, date(2026, 12, 1), source="system"),
                    mk("賣", 110, 1000, date(2026, 12, 2), source="manual")])


# ───────────────────────── 3. 含成本 ─────────────────────────

def test_fee_floors_not_rounds():
    # 100*1000*0.001425*0.65 = 92.625 → 92（捨去，不是四捨五入成93）
    assert calc_fee(100, 1000, TEST_COSTS) == 92


def test_fee_minimum_round_lot():
    # 10*1000*0.001425*0.65 = 9.26 → 低於整股最低20元
    assert calc_fee(10, 1000, TEST_COSTS) == 20


def test_fee_minimum_odd_lot():
    # 100*10 股：0.9 → floor=0 → 零股最低1元
    assert calc_fee(100, 10, TEST_COSTS) == 1
    # 1500 股不是1000的倍數，視為零股，但金額夠大時用比例算
    assert calc_fee(100, 1500, TEST_COSTS) == int(100 * 1500 * 0.001425 * 0.65)  # 138


def test_sell_tax_stock_etf_day_trade():
    d = date(2026, 12, 8)
    assert calc_sell_tax(100, 1000, False, False, TEST_COSTS, d) == 300    # 0.3%
    assert calc_sell_tax(100, 1000, True, False, TEST_COSTS, d) == 100     # ETF 0.1%
    assert calc_sell_tax(100, 1000, False, True, TEST_COSTS, d) == 150     # 現股當沖減半
    assert calc_sell_tax(100, 1000, True, True, TEST_COSTS, d) == 100      # ETF優先，當沖不減半


def test_day_trade_discount_expires():
    assert calc_sell_tax(100, 1000, False, True, TEST_COSTS, date(2027, 12, 31)) == 150  # 最後一天仍有
    assert calc_sell_tax(100, 1000, False, True, TEST_COSTS, date(2028, 1, 3)) == 300    # 落日後一般稅率


def test_sell_tax_floors():
    # 101*1000*0.003 = 303.0；99.5*1000*0.003 = 298.5 → 298
    assert calc_sell_tax(99.5, 1000, False, False, TEST_COSTS, date(2026, 12, 8)) == 298


def test_costs_can_turn_small_win_into_loss():
    # 毛利 +100，但來回成本 > 100 → net 為負，績效統計要算虧損
    b = mk("買", 100, 1000, date(2026, 12, 1), fee=calc_fee(100, 1000, TEST_COSTS))
    s = mk("賣", 100.1, 1000, date(2026, 12, 2),
           fee=calc_fee(100.1, 1000, TEST_COSTS),
           tax=calc_sell_tax(100.1, 1000, False, False, TEST_COSTS, date(2026, 12, 2)))
    [t] = match_fifo([b, s])
    assert t.gross_pnl == pytest.approx(100)
    assert t.net_pnl < 0
    assert compute_stats([t]).win_rate == 0.0


def test_slippage_zero_by_default():
    assert apply_slippage(100, 1000, "買", TEST_COSTS) == (100, 0.0)


def test_slippage_direction_and_amount():
    costs = {**TEST_COSTS, "slippage": {"pct": 0.001}}
    buy_price, buy_amt = apply_slippage(100, 1000, "買", costs)
    sell_price, sell_amt = apply_slippage(100, 1000, "賣", costs)
    assert buy_price == 100.1 and buy_amt == 100.0     # 買貴一點
    assert sell_price == 99.9 and sell_amt == 100.0    # 賣便宜一點；金額一律正數


def test_strip_slippage_gives_no_slippage_comparison():
    costs = {**TEST_COSTS, "slippage": {"pct": 0.001}}
    bp, ba = apply_slippage(100, 1000, "買", costs)
    sp, sa = apply_slippage(110, 1000, "賣", costs)
    b = mk("買", bp, 1000, date(2026, 12, 1), fee=92, slippage_amount=ba)
    s = mk("賣", sp, 1000, date(2026, 12, 2), fee=101, tax=330, slippage_amount=sa)
    [t] = match_fifo([b, s])
    assert t.slippage_cost == ba + sa == 210
    actual = compute_stats([t])
    no_slip = compute_stats([t], strip_slippage=True)
    assert no_slip.expectancy - actual.expectancy == pytest.approx(210)


def test_stats_use_net_not_gross():
    wins = mk("買", 100, 1000, date(2026, 12, 1), fee=92), mk("賣", 110, 1000, date(2026, 12, 2), fee=101, tax=330)
    loss = mk("買", 100, 1000, date(2026, 12, 3), code="2317", fee=92), mk("賣", 95, 1000, date(2026, 12, 4), code="2317", fee=88, tax=285)
    stats = compute_stats(match_fifo([*wins, *loss]))
    # 贏 9477；輸 -5000-92-88-285 = -5465
    assert stats.total_trades == 2 and stats.win_rate == 0.5
    assert stats.avg_win == 9477 and stats.avg_loss == -5465
    assert stats.expectancy == pytest.approx((9477 - 5465) / 2)
    assert stats.profit_factor == pytest.approx(9477 / 5465)
    assert stats.max_drawdown == 5465
    assert stats.equity_curve[-1] == (date(2026, 12, 4), 9477 - 5465)


# ───────────────────────── 4. 沒有停損價 ─────────────────────────

def test_no_stop_loss_gives_none_r_multiple():
    b = mk("買", 100, 1000, date(2026, 12, 1), fee=92, stop=None)
    s = mk("賣", 110, 1000, date(2026, 12, 2), fee=101, tax=330)
    [t] = match_fifo([b, s])
    assert t.r_multiple is None
    assert t.net_pnl == 9477                      # 損益本身不受影響


def test_no_stop_loss_stats_have_no_r():
    b = mk("買", 100, 1000, date(2026, 12, 1), stop=None)
    s = mk("賣", 110, 1000, date(2026, 12, 2))
    stats = compute_stats(match_fifo([b, s]))
    assert stats.avg_r_multiple is None and stats.trades_with_r == 0
    assert stats.total_trades == 1                # 沒有R值仍計入其他統計


def test_with_stop_loss_r_multiple():
    # 買100停損95 → 每股風險5，1000股風險5000；net 9477 → R = 1.8954
    b = mk("買", 100, 1000, date(2026, 12, 1), fee=92, stop=95)
    s = mk("賣", 110, 1000, date(2026, 12, 2), fee=101, tax=330)
    [t] = match_fifo([b, s])
    assert t.r_multiple == pytest.approx(9477 / 5000)


def test_scale_in_with_stop_loss_uses_matched_entry_risk():
    # 兩批買入停損不同：100停95、110停100；風險 = 1000*5 + 1000*10 = 15000
    fills = [mk("買", 100, 1000, date(2026, 12, 1), stop=95),
             mk("買", 110, 1000, date(2026, 12, 2), stop=100),
             mk("賣", 120, 2000, date(2026, 12, 5), fee=0, tax=0)]
    [t] = match_fifo(fills)
    assert t.net_pnl == 2000 * 120 - (100000 + 110000) == 30000
    assert t.r_multiple == pytest.approx(30000 / 15000)


def test_any_entry_without_stop_loss_makes_whole_trade_none():
    # 其中一批沒有停損價 → 整輪 R 倍數不可算（寧可 None，不用部分資料硬算）
    fills = [mk("買", 100, 1000, date(2026, 12, 1), stop=95),
             mk("買", 110, 1000, date(2026, 12, 2), stop=None),
             mk("賣", 120, 2000, date(2026, 12, 5))]
    [t] = match_fifo(fills)
    assert t.r_multiple is None


def test_stop_loss_equal_to_entry_price_gives_none_not_crash():
    # 停損價 == 進場價 → 風險 0，不能除以 0
    fills = [mk("買", 100, 1000, date(2026, 12, 1), stop=100),
             mk("賣", 110, 1000, date(2026, 12, 2))]
    [t] = match_fifo(fills)
    assert t.r_multiple is None


def test_mixed_r_and_no_r_trades_average_only_those_with_r():
    t_with = match_fifo([mk("買", 100, 1000, date(2026, 12, 1), stop=95),
                         mk("賣", 110, 1000, date(2026, 12, 2))])[0]   # net 10000 → R=2
    t_without = match_fifo([mk("買", 50, 1000, date(2026, 12, 3), code="2303"),
                            mk("賣", 55, 1000, date(2026, 12, 4), code="2303")])[0]
    stats = compute_stats([t_with, t_without])
    assert stats.trades_with_r == 1
    assert stats.avg_r_multiple == pytest.approx(2.0)


def test_stats_on_empty_list():
    s = compute_stats([])
    assert s.total_trades == 0 and s.win_rate == 0.0 and s.max_drawdown == 0.0
    assert s.profit_factor is None and s.avg_r_multiple is None and s.equity_curve == []

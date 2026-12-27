"""相對強度門檻：只買當天動能排名在前段的股票。

來源：2026-12-26 聯合課程（但丁老師）——「從強勢族群裡挑**技術面最強勢的領漲
個股**操作」，而且要有一定的交易量。使用者 2026-12-27 確認本回測用的
liquidity-100 中性池「的確不會是」課程講的那種池子。

為什麼需要這條：
  backtest_2026-12-26.md  中性股票池上這套規則不賺錢（平均R 九格全負）
  backtest_2026-12-27.md  光把排序依據從成交值換成動能就差 30 個百分點
  holdings_sweep_2026-12-27.md  新規則（試單＋平台優先）在中性池上 33/45 格惡化
三份都指向同一個假設：**這套 SOP 的前提是選股已經在上游做完了**，而回測一直把
它套在「只用流動性篩出來的 100 檔」上。這條門檻就是用來驗那個假設。

⚠️ 這是**門檻**不是排序。2026-12-27 已經做過排序版（priority.sort_key=
momentum_20d）：那只決定「訊號太多時誰先拿到部位空位」，弱勢股照買不誤，
只是排後面。門檻則是直接不買。

排名的母體是**當天整個股票池**（plan_orders 收到的 signals 含全部標的，不是
只有買訊），不是「當天的買進候選」——候選只有兩三檔時「前 30%」會變成 0~1 檔，
那個數字就沒有意義了。

⚠️ 真正的族群篩選（算各產業族群的強度、只在強勢族群裡選股）目前做不到：
industry_groups 只涵蓋 49 檔、跟 liquidity-100 只重疊 26 檔，多數族群在池子裡
只有 1~3 檔。要做得先用 FinMind TaiwanStockInfo 的 industry_category 補全分類。
在那之前，池內相對強度是「挑最強勢的」可操作化的版本。

用法：python3 -m pytest test_momentum_rank_gate.py -q
"""
from datetime import date

import pytest

import paper_engine as pe
from ledger_store import Account


def _account(**kw):
    base = dict(account_id="bt", label="回測", initial_capital=1_000_000.0,
                max_position_pct=0.10, max_holdings_count=8, max_loss_pct=0.01)
    base.update(kw)
    return Account(**base)


def _row(code, momentum, signal="買進"):
    return pe.SignalRow(code=code, name=f"股{code}", signal=signal, close=100.0,
                        stop_loss=90.0, avg_trade_value_20d=9e9,
                        momentum_20d=momentum)


# 10 檔，動能 0.00 ~ 0.09，全部都是買訊
_UNIVERSE = [_row(f"{1000 + i}", i / 100.0) for i in range(10)]


def _plan(min_rank=None):
    return pe.plan_orders(date(2026, 12, 27), _account(), 1_000_000.0, 1_000_000.0,
                          [], _UNIVERSE, min_momentum_rank=min_rank)


def test_default_is_no_gate_at_all():
    """不給就是不篩＝零行為變更。"""
    plan = _plan()

    assert len(plan.orders) == 8, "只受持股檔數上限限制"
    assert not any(s["binding_constraint"] == "momentum_rank" for s in plan.skipped)


def test_top_30_percent_keeps_only_the_strongest_three():
    """10 檔取前 30% → 動能最高的 3 檔（1009/1008/1007）。"""
    plan = _plan(0.3)

    assert sorted(o.code for o in plan.orders) == ["1007", "1008", "1009"]


def test_the_rejected_ones_are_recorded_with_a_reason():
    """被門檻刷掉要留稽核紀錄，不能靜默消失——報告要看得出刷掉多少。"""
    plan = _plan(0.3)
    gated = [s for s in plan.skipped if s["binding_constraint"] == "momentum_rank"]

    assert len(gated) == 7
    assert all("動能" in r for s in gated for r in s["reasons"])


def test_rank_is_measured_against_the_whole_universe_not_just_buy_signals():
    """母體是當天整個池子。這裡只有 2 檔有買訊、但池子有 10 檔，
    那 2 檔若動能墊底就該全部被刷掉——若拿「買進候選」當母體，
    前 30% 會變成「那 2 檔裡的第 1 檔」，等於門檻失效。"""
    universe = [_row(f"{1000 + i}", i / 100.0, signal="觀望") for i in range(10)]
    universe[0] = _row("1000", 0.00)          # 動能最低，但有買訊
    universe[1] = _row("1001", 0.01)          # 第二低，有買訊

    plan = pe.plan_orders(date(2026, 12, 27), _account(), 1_000_000.0, 1_000_000.0,
                          [], universe, min_momentum_rank=0.3)

    assert plan.orders == []


def test_gate_does_not_block_sells():
    """門檻只擋買進。已持有的部位要出場時不該被動能擋住——
    跟流動性門檻同一個設計（出不掉是 fill_rules 那層的事）。"""
    from performance import Position
    positions = [Position(account_id="bt", code="1000", shares=1000, avg_cost=100.0)]
    universe = [_row("1000", 0.00, signal="賣出減碼")] + _UNIVERSE[1:]

    plan = pe.plan_orders(date(2026, 12, 27), _account(), 1_000_000.0, 1_000_000.0,
                          positions, universe, min_momentum_rank=0.3)

    assert any(o.code == "1000" and o.side == "賣" for o in plan.orders)


@pytest.mark.parametrize("bad", [-0.1, 0.0, 1.5])
def test_nonsense_thresholds_raise(bad):
    """0 會刷掉全部、>1 沒有意義。跑出一張全空的表卻「成功」最難查。"""
    with pytest.raises(ValueError, match="min_momentum_rank"):
        _plan(bad)


def test_rank_one_means_everyone_passes():
    """1.0＝前 100%＝不篩，但走的是門檻的程式路徑（跟 None 不同）。"""
    plan = _plan(1.0)

    assert len(plan.orders) == 8

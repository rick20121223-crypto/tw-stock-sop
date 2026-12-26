"""priority.sort_key 要真的能切換「同日訊號搶部位空位時誰優先」的依據。

為什麼需要：docs/backtest_2026-12-26.md 量到 `holdings_count` 是中性股票池
（liquidity）的頭號瓶頸——4,130~5,089 次擋下，遠超過 core 的 145~255 次。
100 檔候選搶 8 個空位時，**誰排前面幾乎決定了全部績效**。而 2026-12-26
之前 trading_rules.yaml 的 `priority.sort_key` 其實是裝飾用的：
paper_engine 不管那個鍵是什麼，餵進 prioritize_candidates 的值一律是
`row.avg_trade_value_20d`（成交值），也就是**照流動性排，不是照強弱排**。

2026-12-26 聯合課程（但丁老師）講的是相反的事：族群要「挑技術面最強勢的
**領漲**個股」操作。要驗這件事就得先讓排序依據可以換——這支測試管的是
「換得動」這件事本身，換了之後績效如何是回測的事，不是這裡。

⚠️ 預設值不動（仍是 avg_trade_value_20d），所以既有回測結果不受影響。

用法（在專案資料夾內執行，不需要API）：
    python3 -m pytest test_priority_sort_key.py -q
"""
from datetime import date

import pytest

import paper_engine as pe
from ledger_store import Account


def _account(**kwargs):
    defaults = dict(account_id="bt", label="回測", initial_capital=1_000_000.0,
                     max_position_pct=0.10, max_holdings_count=8, max_loss_pct=0.01)
    defaults.update(kwargs)
    return Account(**defaults)


def _signal(code, turnover, momentum):
    """成交值與動能**刻意給相反的排名**，兩種排序才分得出來。"""
    return pe.SignalRow(code=code, name=f"股{code}", signal="買進", close=100.0,
                         stop_loss=90.0, avg_trade_value_20d=turnover,
                         momentum_20d=momentum)


# 成交值排序：A > B > C；動能排序：C > B > A
_ROWS = [
    _signal("1111", turnover=9e9, momentum=0.01),
    _signal("2222", turnover=5e9, momentum=0.10),
    _signal("3333", turnover=1e9, momentum=0.30),
]


def _plan(priority=None):
    return pe.plan_orders(date(2026, 12, 24), _account(), 1_000_000.0, 1_000_000.0,
                           [], _ROWS, priority=priority)


def test_default_still_ranks_by_turnover():
    """不傳 priority 就讀 trading_rules.yaml，預設行為必須跟改動前一模一樣。"""
    plan = _plan()

    assert [o.code for o in plan.orders] == ["1111", "2222", "3333"]
    assert [o.priority_rank for o in plan.orders] == [1, 2, 3]


def test_momentum_sort_key_ranks_by_momentum():
    """sort_key 換成 momentum_20d 時，排序要真的翻過來。"""
    plan = _plan({"sort_key": "momentum_20d", "descending": True})

    assert [o.code for o in plan.orders] == ["3333", "2222", "1111"]
    assert [o.priority_rank for o in plan.orders] == [1, 2, 3]
    assert "momentum_20d" in plan.orders[0].priority_reason


def test_sort_key_does_not_disable_the_liquidity_floor():
    """換排序依據不等於放寬流動性門檻——動能最強但成交值不足的那檔，
    仍然要被 liquidity 擋在門外（買得進去也賣不掉）。"""
    thin = _signal("4444", turnover=pe._MIN_AVG_TRADE_VALUE - 1, momentum=0.99)
    plan = pe.plan_orders(date(2026, 12, 24), _account(), 1_000_000.0, 1_000_000.0,
                           [], _ROWS + [thin],
                           priority={"sort_key": "momentum_20d", "descending": True})

    assert "4444" not in [o.code for o in plan.orders]
    assert [s["binding_constraint"] for s in plan.skipped] == ["liquidity"]


def test_unknown_sort_key_raises_instead_of_silently_falling_back():
    """yaml 打錯字時要當場炸掉。靜默退回成交值排序的話，整個實驗會以為
    自己在測動能排序、其實測的是對照組——那種錯誤看不出來。"""
    with pytest.raises(KeyError, match="momentum20d"):
        _plan({"sort_key": "momentum20d", "descending": True})


def test_momentum_is_a_declared_field_with_a_safe_default():
    """既有呼叫端（pages/、每日紙上交易）不傳 momentum 也要能用，
    預設 0.0＝「沒算」，不是算出來剛好是 0。"""
    row = pe.SignalRow(code="2330", name="台積電", signal="買進", close=100.0)

    assert row.momentum_20d == 0.0

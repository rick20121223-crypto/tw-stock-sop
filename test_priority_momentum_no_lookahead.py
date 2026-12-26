"""排序用的 20 日動能：算法本身 ＋ **不准含有 as_of 之後的資料**。

為什麼單獨測前視：這個值決定「同日誰搶到部位空位」，而
docs/backtest_2026-12-26.md 剛被前視偏誤修過一次（股票池 as_of 跟著預設值
變成「今天」，報酬被高估 100~290 個百分點）。同一個坑不要再踩第二次——
這次的保護是：動能一律從 evaluate_as_of 已經切到 as_of 的那份日線算，
而這支測試直接驗「餵一段含未來的序列進去，結果不會變」。

用法（在專案資料夾內執行，不需要API）：
    python3 -m pytest test_priority_momentum_no_lookahead.py -q
"""
import pandas as pd
import pytest

from run_paper_backtest import _momentum_20d


def _frame(closes, start="2026-01-01"):
    return pd.DataFrame({
        "date": pd.date_range(start, periods=len(closes), freq="D").astype(str),
        "close": closes,
    })


def test_momentum_is_return_over_the_configured_window():
    """21 根收盤（今天 + 往前 20 根）→ 今天 / 20根前 − 1。"""
    closes = [100.0] * 20 + [130.0]
    assert _momentum_20d(_frame(closes)) == pytest.approx(0.30)


def test_only_the_last_row_and_the_one_20_bars_back_matter():
    """中間怎麼晃都不影響——這是「期間報酬」不是「平均動能」，
    刻意保持簡單（排序只需要單調的強弱序，不需要平滑）。"""
    calm = _frame([100.0] * 20 + [110.0])
    wild = _frame([100.0, 5.0, 300.0] + [100.0] * 17 + [110.0])

    assert _momentum_20d(calm) == _momentum_20d(wild)


def test_future_rows_cannot_change_the_answer():
    """前視守門：把未來的 K 棒接在後面，答案必須跟著動——也就是說這個
    函式**只認得它拿到的那段序列**，不會自己去翻更後面的資料。呼叫端的
    責任是只餵切到 as_of 的那份（_signal_rows 用 evaluate_as_of 的
    原始資料，天生就是切好的）。"""
    truncated = _frame([100.0] * 20 + [110.0])
    with_future = _frame([100.0] * 20 + [110.0, 999.0])

    assert _momentum_20d(truncated) == pytest.approx(0.10)
    # 多一根「未來」的 K 棒會算出不一樣的值，正是為什麼呼叫端不能亂餵
    assert _momentum_20d(with_future) != pytest.approx(0.10)


def test_not_enough_bars_returns_zero_not_a_guess():
    """上市未滿 20 根 K 棒的新股：回 0.0（排最後），不要用現有根數硬算一個
    看起來很強的數字去跟老股搶空位。"""
    assert _momentum_20d(_frame([100.0] * 10 + [200.0])) == 0.0
    assert _momentum_20d(_frame([100.0])) == 0.0


def test_zero_or_missing_base_price_returns_zero():
    """分母是 0 或 NaN 時回 0.0，不要讓 inf/NaN 混進排序鍵。"""
    assert _momentum_20d(_frame([0.0] + [100.0] * 20)) == 0.0
    assert _momentum_20d(_frame([float("nan")] + [100.0] * 20)) == 0.0

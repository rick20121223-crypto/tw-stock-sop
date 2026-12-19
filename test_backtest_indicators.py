"""backtest/indicators.py 的交叉偵測與斜率分類——原本零測試。

這幾個函式是 backtest/ 那套事件統計（sell_signals / buy_signals / w_bottom）
判斷「今天有沒有死叉／金叉」「均線在上揚還是下彎」的唯一依據，全 repo 一個
測試都沒有。它們全是 off-by-one 的經典地雷區：交叉偵測要比「昨天」跟「今天」
兩根，邊界用 > 還是 >= 會決定「碰到但沒穿過」算不算交叉。
"""
import numpy as np
import pandas as pd

from backtest.indicators import (
    KD365_PARAMS,
    crossed_down,
    crossed_down_recently,
    crossed_up,
    crossed_up_recently,
    run_indicators,
    slope_classify,
)


def _s(values):
    return pd.Series(values, dtype=float)


class TestCrossDetection:
    def test_cross_down_fires_on_the_day_it_happens(self):
        fast = _s([10, 11, 9])
        slow = _s([10, 10, 10])
        assert crossed_down(fast, slow).tolist() == [False, False, True]

    def test_cross_up_fires_on_the_day_it_happens(self):
        fast = _s([10, 9, 11])
        slow = _s([10, 10, 10])
        assert crossed_up(fast, slow).tolist() == [False, False, True]

    def test_touching_without_crossing_is_not_a_cross(self):
        """貼上去又彈開不算交叉。邊界條件寫成 > 而不是 >= 的話，「昨天剛好
        相等、今天往下」就不會被認定成死叉——那是最常見的那種漏判。"""
        fast = _s([11, 10, 11])      # 碰到 slow 之後又往上
        slow = _s([10, 10, 10])
        assert crossed_down(fast, slow).tolist() == [False, False, False]

    def test_equal_yesterday_then_below_today_is_a_cross_down(self):
        """昨天相等、今天跌破＝死叉（shift(1) >= slow.shift(1) 那個 >= 就是
        為了這個情形）。"""
        fast = _s([11, 10, 9])
        slow = _s([10, 10, 10])
        assert crossed_down(fast, slow).tolist() == [False, False, True]

    def test_first_bar_is_never_a_cross(self):
        """第一根沒有「昨天」可以比。"""
        assert crossed_down(_s([9]), _s([10])).iloc[0] == False  # noqa: E712
        assert crossed_up(_s([11]), _s([10])).iloc[0] == False   # noqa: E712

    def test_staying_below_is_not_a_repeated_cross(self):
        """持續在下方不是每天都在死叉——這個搞錯的話事件統計會把一段趨勢
        算成幾十個獨立訊號。"""
        fast = _s([11, 9, 8, 7])
        slow = _s([10, 10, 10, 10])
        assert crossed_down(fast, slow).tolist() == [False, True, False, False]


class TestCrossedRecently:
    def test_window_includes_today(self):
        fast = _s([11, 9, 8, 7, 6])
        slow = _s([10, 10, 10, 10, 10])
        # 死叉發生在 index 1
        recent2 = crossed_down_recently(fast, slow, n=2).tolist()
        assert recent2 == [False, True, True, False, False]

    def test_longer_window_keeps_it_alive_longer(self):
        fast = _s([11, 9, 8, 7, 6])
        slow = _s([10, 10, 10, 10, 10])
        assert crossed_down_recently(fast, slow, n=4).tolist() == \
            [False, True, True, True, True]

    def test_crossed_up_recently_mirrors_it(self):
        fast = _s([9, 11, 12])
        slow = _s([10, 10, 10])
        assert crossed_up_recently(fast, slow, n=2).tolist() == [False, True, True]


class TestSlopeClassify:
    def test_classifies_against_the_value_lookback_days_ago(self):
        series = _s([10, 11, 12, 13])
        assert slope_classify(series, lookback=2).tolist()[2:] == ["上揚", "上揚"]

    def test_flat_when_unchanged(self):
        series = _s([10, 10, 10])
        assert slope_classify(series, lookback=2).iloc[2] == "走平"

    def test_down_when_lower_than_before(self):
        series = _s([13, 12, 11])
        assert slope_classify(series, lookback=2).iloc[2] == "下彎"

    def test_insufficient_history_is_nan_not_flat(self):
        """回看不到那麼多根時是 NaN，不是「走平」。判成走平的話暖身期會被
        當成「盤整」而不是「資料不足」——那是兩件完全不同的事。"""
        out = slope_classify(_s([10, 11, 12]), lookback=2)
        assert out.iloc[:2].isna().all()

    def test_threshold_creates_a_dead_zone(self):
        """門檻是雜訊容忍：差距小於門檻時判走平。預設0＝嚴格比大小
        （依使用者規格），這裡驗證帶了門檻之後真的會形成死區。"""
        series = _s([10.0, 10.0, 10.5])
        assert slope_classify(series, lookback=2, threshold=1.0).iloc[2] == "走平"
        assert slope_classify(series, lookback=2, threshold=0.0).iloc[2] == "上揚"


def test_run_indicators_produces_both_kd_parameter_sets():
    """KD(9,3,3) 與 KD(36,5,5) 要並存、不互相覆蓋——這是 calc_kd 當初泛化
    出 k_col/d_col 參數的全部理由。"""
    closes = [100.0 + (i % 11) for i in range(80)]
    df = pd.DataFrame({
        "date": [f"2026-01-{i + 1:02d}" for i in range(80)],
        "open": closes, "max": [c + 2 for c in closes], "min": [c - 2 for c in closes],
        "close": closes, "volume": [1000.0] * 80,
    })
    out = run_indicators(df)

    for col in ("DIF", "MACD_signal", "K", "D", "K365", "D365", "BBI", "MA35"):
        assert col in out.columns, f"run_indicators 少了 {col}"
    assert KD365_PARAMS["n"] == 36 and KD365_PARAMS["m1"] == 5 and KD365_PARAMS["m2"] == 5
    assert not np.allclose(out["K"].tail(20), out["K365"].tail(20)), (
        "KD(9,3,3) 與 KD(36,5,5) 算出來一模一樣，代表其中一組的參數沒生效")

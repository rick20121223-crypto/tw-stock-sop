"""還原流程的「除權息以外」那兩種事件：股票分割（含面額變更）與減資。

為什麼需要這支：原本的還原只用 TaiwanStockDividendResult，只涵蓋除權除息。
0050 在 2025-06-18 做了 1:4 分割，整條含息序列因此被硬生生砍掉約 75%
（docs/backtest_2026-12-25.md 的第一條警語就是這件事），而減資造成的向上
斷層同樣還原不掉。兩者 FinMind 免費額度都查得到
（TaiwanStockSplitPrice / TaiwanStockCapitalReductionReferencePrice），
拿得到就不該只在報告裡寫「已知限制」。

兩個方向不能搞混，這是本支測試的重點：
    除權息    還原序列往前乘 ratio；含息序列往後乘 1/ratio（股利重新投入
              是真的報酬，要補回來）
    分割/減資  兩條序列**都**只往前乘 ratio。分割不是報酬，是單位換算——
              含息序列要是也往後乘 1/0.25，1:4 分割會憑空生出 +300% 報酬，
              從「低估 75%」變成「高估 300%」，比原本的 bug 還糟。
"""
import unittest

import pandas as pd

import backtest.data_fetch as data_fetch
from backtest.data_fetch import (
    apply_back_adjustment,
    apply_total_return_adjustment,
    detect_price_gaps,
    fetch_capital_reduction_events,
    fetch_split_events,
)

# 0050 真實事件：分割前最後交易日 2025-06-10 收 188.65，2025-06-18 以參考價
# 47.16 恢復交易（188.65 / 4 = 47.1625）。
_SPLIT_ROW = {
    "date": "2025-06-18", "stock_id": "0050", "type": "分割",
    "before_price": 188.65, "after_price": 47.16,
    "max_price": 51.85, "min_price": 42.45, "open_price": 47.16,
}
# 3481 群創真實事件：現金減資，股數變少所以參考價**往上**（ratio > 1）。
_REDUCTION_ROWS = [
    {"date": "2023-08-28", "stock_id": "3481",
     "ClosingPriceonTheLastTradingDay": 14.35, "PostReductionReferencePrice": 14.57,
     "ReasonforCapitalReduction": "Cash refund"},
    {"date": "2024-08-26", "stock_id": "3481",
     "ClosingPriceonTheLastTradingDay": 14.55, "PostReductionReferencePrice": 15.17,
     "ReasonforCapitalReduction": "Cash refund"},
]


def _ohlc(dates, closes):
    return pd.DataFrame({
        "date": dates, "open": closes, "max": closes, "min": closes, "close": closes,
    })


class TestFetchSplitEvents(unittest.TestCase):
    def setUp(self):
        self._patches = []

    def tearDown(self):
        for target, attr, original in self._patches:
            setattr(target, attr, original)

    def _patch(self, attr, value):
        self._patches.append((data_fetch, attr, getattr(data_fetch, attr)))
        setattr(data_fetch, attr, value)

    def test_returns_date_and_ratio(self):
        """跟 fetch_dividend_events() 同一個形狀：[date, ratio]，
        ratio = after_price / before_price，這樣三種事件可以餵進同一個還原函式。"""
        self._patch("CACHE_DIR", self._tmp())
        self._patch("fetch_finmind", lambda *a, **k: pd.DataFrame([_SPLIT_ROW]))

        events = fetch_split_events("0050", "2023-01-01", "2026-12-25")

        self.assertEqual(list(events.columns), ["date", "ratio"])
        self.assertEqual(events["date"].tolist(), ["2025-06-18"])
        self.assertAlmostEqual(float(events["ratio"].iloc[0]), 47.16 / 188.65, places=6)

    def test_no_events_returns_empty_frame_with_the_same_columns(self):
        self._patch("CACHE_DIR", self._tmp())
        self._patch("fetch_finmind", lambda *a, **k: pd.DataFrame())

        events = fetch_split_events("2330", "2023-01-01", "2026-12-25")

        self.assertTrue(events.empty)
        self.assertEqual(list(events.columns), ["date", "ratio"])

    def test_api_failure_is_not_cached_as_no_events(self):
        """402（免費額度用完）跟「這檔真的沒有分割」是**完全不同的兩件事**。
        失敗時要讓例外往上拋、而且不可以留下一個空的快取檔——留下來的話
        下一次重跑會讀到那個空檔，把「查不到」當成「沒有」，錯誤從此無聲。"""
        cache_dir = self._tmp()
        self._patch("CACHE_DIR", cache_dir)

        def _boom(*a, **k):
            raise RuntimeError("FinMind API 錯誤（HTTP 402）：Requests reach the upper limit.")

        self._patch("fetch_finmind", _boom)

        with self.assertRaises(RuntimeError):
            fetch_split_events("0050", "2023-01-01", "2026-12-25")
        self.assertEqual(list(cache_dir.glob("*.csv")), [],
                         "API 失敗不可以留下快取檔，否則下次重跑會把「查不到」讀成「沒有」")

    def _tmp(self):
        import tempfile
        from pathlib import Path
        d = Path(tempfile.mkdtemp())
        return d


class TestFetchCapitalReductionEvents(TestFetchSplitEvents):
    """繼承只是為了共用 _patch/_tmp，測的是另一個函式。"""

    def test_returns_date_and_ratio(self):
        self._patch("CACHE_DIR", self._tmp())
        self._patch("fetch_finmind", lambda *a, **k: pd.DataFrame(_REDUCTION_ROWS))

        events = fetch_capital_reduction_events("3481", "2023-01-01", "2026-12-25")

        self.assertEqual(list(events.columns), ["date", "ratio"])
        self.assertEqual(events["date"].tolist(), ["2023-08-28", "2024-08-26"])
        # 減資後參考價往上，所以 ratio > 1（除權息永遠 < 1，分割 < 1）
        self.assertAlmostEqual(float(events["ratio"].iloc[0]), 14.57 / 14.35, places=6)
        self.assertGreater(float(events["ratio"].iloc[0]), 1.0)

    def test_no_events_returns_empty_frame_with_the_same_columns(self):
        self._patch("CACHE_DIR", self._tmp())
        self._patch("fetch_finmind", lambda *a, **k: pd.DataFrame())

        events = fetch_capital_reduction_events("2330", "2023-01-01", "2026-12-25")

        self.assertTrue(events.empty)
        self.assertEqual(list(events.columns), ["date", "ratio"])

    def test_api_failure_is_not_cached_as_no_events(self):
        cache_dir = self._tmp()
        self._patch("CACHE_DIR", cache_dir)

        def _boom(*a, **k):
            raise RuntimeError("FinMind API 錯誤（HTTP 402）：Requests reach the upper limit.")

        self._patch("fetch_finmind", _boom)

        with self.assertRaises(RuntimeError):
            fetch_capital_reduction_events("3481", "2023-01-01", "2026-12-25")
        self.assertEqual(list(cache_dir.glob("*.csv")), [])


class TestBackAdjustmentAcrossSplit(unittest.TestCase):
    """訊號用的還原序列：分割跟除權息同方向（事件日之前乘 ratio）。"""

    def test_split_gap_is_removed(self):
        df = _ohlc(["2025-06-10", "2025-06-18"], [188.65, 47.57])
        events = pd.DataFrame({"date": ["2025-06-18"], "ratio": [47.16 / 188.65]})

        out = apply_back_adjustment(df, events)

        # 47.16 是交易所公告的參考價（2位小數），不是 188.65/4 = 47.1625——
        # 還原一律用公告值，跟除權息同一個口徑，差的那 0.005% 是公告四捨五入
        self.assertAlmostEqual(out.loc[0, "close"], 47.16, places=6)
        self.assertAlmostEqual(out.loc[1, "close"], 47.57, places=6)
        self.assertTrue(detect_price_gaps(out).empty,
                        "分割還原之後 detect_price_gaps 不該再把那天標成斷層")

    def test_capital_reduction_lifts_earlier_prices(self):
        """減資 ratio > 1，往前還原是把事件日之前的價格**乘大**，
        把向上的斷層抹平。"""
        df = _ohlc(["2023-08-25", "2023-08-28"], [14.35, 14.57])
        events = pd.DataFrame({"date": ["2023-08-28"], "ratio": [14.57 / 14.35]})

        out = apply_back_adjustment(df, events)

        self.assertAlmostEqual(out.loc[0, "close"], 14.57, places=6)
        self.assertAlmostEqual(out.loc[1, "close"], 14.57, places=6)


class TestContinuityOnlyAdjustment(unittest.TestCase):
    """「純價格」對照序列：要做分割/減資的單位換算，但**不**做股利還原。

    報告裡「同期0050含息 +258%（純價格 X%）」的那個 X：它的用途是讓人看出
    「這段報酬裡有多少是配息貢獻的」，所以不能含息。但它一樣跨過 2025-06-18
    的 1:4 分割——不做單位換算的話那欄會是 -19.41%，印在 +258% 旁邊剛好是
    舊報告警告過的「照字面看就會錯」。"""

    def test_split_is_converted_but_dividends_are_not_added_back(self):
        df = _ohlc(["2025-06-10", "2025-06-18", "2025-07-01"], [188.65, 47.57, 46.62])
        dividends = pd.DataFrame({"date": ["2025-07-01"], "ratio": [0.98]})
        splits = pd.DataFrame({"date": ["2025-06-18"], "ratio": [47.16 / 188.65]})

        out = apply_back_adjustment(df, splits)

        # 分割做了單位換算
        self.assertAlmostEqual(out.loc[0, "close"], 47.16, places=6)
        # 除息的向下缺口**留著**（沒有把股利加回去），這正是「純價格」的定義
        self.assertAlmostEqual(out.loc[2, "close"], 46.62, places=6)
        del dividends  # 刻意沒用到：純價格序列不吃除權息事件

    def test_price_only_return_across_the_split_is_not_minus_75_percent(self):
        """0050 實際數字的縮影：110.75 → 89.25 跨過 1:4 分割。
        不換算是 -19.41%（錯），換算後約 +222%（對）。"""
        df = _ohlc(["2023-01-03", "2025-06-18", "2026-12-24"],
                    [110.75, 47.57, 89.25])
        splits = pd.DataFrame({"date": ["2025-06-18"], "ratio": [47.16 / 188.65]})

        out = apply_back_adjustment(df, splits)
        ret = out.loc[2, "close"] / out.loc[0, "close"] - 1

        self.assertGreater(ret, 2.0)
        self.assertAlmostEqual(ret, 89.25 / (110.75 * 47.16 / 188.65) - 1, places=6)


class TestTotalReturnAcrossSplit(unittest.TestCase):
    """含息序列：股利往後補回來，分割/減資只往前做單位換算。"""

    def test_split_does_not_inflate_the_return(self):
        """1:4 分割前後價格幾乎沒變（188.65 → 47.57×4 = 190.28），含息報酬率
        應該約 +0.9%，不是 +300%、也不是 -75%。"""
        df = _ohlc(["2025-06-10", "2025-06-18"], [188.65, 47.57])
        splits = pd.DataFrame({"date": ["2025-06-18"], "ratio": [47.16 / 188.65]})

        out = apply_total_return_adjustment(
            df, pd.DataFrame(columns=["date", "ratio"]), continuity_events=splits)

        total_return = out.loc[1, "close"] / out.loc[0, "close"] - 1
        self.assertAlmostEqual(total_return, 47.57 / 47.16 - 1, places=6)
        self.assertLess(abs(total_return), 0.05)

    def test_dividends_are_still_grossed_up_when_a_split_is_present(self):
        """兩種事件同時存在時不可以互相抵銷：股利該補的還是要補。
        2025-06-18 分割（ratio 0.25），2025-07-01 除息（ratio 0.98）。"""
        df = _ohlc(["2025-06-10", "2025-06-18", "2025-07-01"], [188.65, 47.57, 46.62])
        dividends = pd.DataFrame({"date": ["2025-07-01"], "ratio": [0.98]})
        splits = pd.DataFrame({"date": ["2025-06-18"], "ratio": [47.16 / 188.65]})

        out = apply_total_return_adjustment(df, dividends, continuity_events=splits)

        # 除息日之後往上乘 1/0.98；分割日之前往下乘 0.25
        self.assertAlmostEqual(out.loc[0, "close"], 188.65 * (47.16 / 188.65), places=6)
        self.assertAlmostEqual(out.loc[1, "close"], 47.57, places=6)
        self.assertAlmostEqual(out.loc[2, "close"], 46.62 / 0.98, places=6)

    def test_continuity_events_default_to_none_keeps_old_behaviour(self):
        """沒傳 continuity_events 時行為跟加這個參數之前完全相同
        （既有呼叫端不會因為這次改動而改變結果）。"""
        df = _ohlc(["2026-01-01", "2026-01-02"], [100.0, 95.0])
        dividends = pd.DataFrame({"date": ["2026-01-02"], "ratio": [0.95]})

        out = apply_total_return_adjustment(df, dividends)

        self.assertAlmostEqual(out.loc[0, "close"], 100.0)
        self.assertAlmostEqual(out.loc[1, "close"], 95.0 / 0.95)


if __name__ == "__main__":
    unittest.main()

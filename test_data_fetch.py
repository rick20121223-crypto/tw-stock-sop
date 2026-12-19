"""backtest/data_fetch.py 的價格還原。

原本這支只測了 apply_total_return_adjustment（跟0050對照含息報酬用的那個
方向），**沒有測 apply_back_adjustment**——也就是回測要拿來算訊號的那一個。
兩個函式用同一組除權息比例、方向相反，只測其中一個等於只守了一半。
detect_price_gaps 同樣沒測，而它是「還原不掉的斷層（例如減資）」唯一的偵測
管道，漏掉的話那些斷層會無聲無息變成假訊號。
"""
import unittest

import pandas as pd

from backtest.data_fetch import (
    apply_back_adjustment,
    apply_total_return_adjustment,
    detect_price_gaps,
)


class TestApplyTotalReturnAdjustment(unittest.TestCase):
    def test_dates_before_event_are_unaffected(self):
        df_raw = pd.DataFrame({
            "date": ["2026-01-01", "2026-01-02", "2026-01-03"],
            "open": [100.0, 100.0, 95.0],
            "max": [100.0, 100.0, 95.0],
            "min": [100.0, 100.0, 95.0],
            "close": [100.0, 100.0, 95.0],
        })
        events = pd.DataFrame({"date": ["2026-01-03"], "ratio": [0.95]})
        result = apply_total_return_adjustment(df_raw, events)
        self.assertAlmostEqual(result.loc[0, "close"], 100.0)
        self.assertAlmostEqual(result.loc[1, "close"], 100.0)

    def test_dates_on_and_after_event_are_grossed_up(self):
        """跟apply_back_adjustment()方向相反：事件日(含)之後的價格要往上乘
        1/ratio，模擬股利重新投入。"""
        df_raw = pd.DataFrame({
            "date": ["2026-01-01", "2026-01-02"],
            "open": [100.0, 95.0], "max": [100.0, 95.0],
            "min": [100.0, 95.0], "close": [100.0, 95.0],
        })
        events = pd.DataFrame({"date": ["2026-01-02"], "ratio": [0.95]})
        result = apply_total_return_adjustment(df_raw, events)
        self.assertAlmostEqual(result.loc[1, "close"], 95.0 / 0.95)

    def test_total_return_exceeds_price_only_return_across_dividend_event(self):
        """除息當天價格下跌95→100純粹是股利造成的價格缺口，含息(總報酬)
        序列應該把這段缺口補回來，報酬率因此比純價格序列的報酬率高、
        約等於0（股利剛好補回價格缺口）。"""
        df_raw = pd.DataFrame({
            "date": ["2026-01-01", "2026-01-02"],
            "open": [100.0, 95.0], "max": [100.0, 95.0],
            "min": [100.0, 95.0], "close": [100.0, 95.0],
        })
        events = pd.DataFrame({"date": ["2026-01-02"], "ratio": [0.95]})
        result = apply_total_return_adjustment(df_raw, events)

        price_only_return = 95.0 / 100.0 - 1
        total_return = result.loc[1, "close"] / result.loc[0, "close"] - 1
        self.assertGreater(total_return, price_only_return)
        self.assertAlmostEqual(total_return, 0.0, places=6)

    def test_multiple_events_compound(self):
        df_raw = pd.DataFrame({
            "date": ["2026-01-01", "2026-01-02", "2026-01-03"],
            "open": [100.0, 90.0, 85.0], "max": [100.0, 90.0, 85.0],
            "min": [100.0, 90.0, 85.0], "close": [100.0, 90.0, 85.0],
        })
        events = pd.DataFrame({"date": ["2026-01-02", "2026-01-03"], "ratio": [0.9, 0.9]})
        result = apply_total_return_adjustment(df_raw, events)
        self.assertAlmostEqual(result.loc[0, "close"], 100.0)
        self.assertAlmostEqual(result.loc[1, "close"], 90.0 / 0.9)
        self.assertAlmostEqual(result.loc[2, "close"], 85.0 / 0.9 / 0.9)

    def test_empty_dataframe_does_not_crash(self):
        df_raw = pd.DataFrame(columns=["date", "open", "max", "min", "close"])
        events = pd.DataFrame({"date": [], "ratio": []})
        result = apply_total_return_adjustment(df_raw, events)
        self.assertTrue(result.empty)


class TestApplyBackAdjustment(unittest.TestCase):
    """向前還原：事件日**之前**（不含當天）的價格乘上 ratio，事件日當天及
    之後維持原值。數學上等同標準的「以目前股價為基準」還原法。"""

    def _df(self, dates, prices):
        return pd.DataFrame({
            "date": dates,
            "open": prices, "max": prices, "min": prices, "close": prices,
        })

    def test_prices_before_the_event_are_scaled_down(self):
        df = self._df(["2026-01-01", "2026-01-02", "2026-01-03"], [100.0, 100.0, 95.0])
        events = pd.DataFrame({"date": ["2026-01-03"], "ratio": [0.95]})
        out = apply_back_adjustment(df, events)
        self.assertAlmostEqual(out.loc[0, "close"], 95.0)
        self.assertAlmostEqual(out.loc[1, "close"], 95.0)

    def test_the_event_day_itself_is_not_scaled(self):
        """除權息當天的價格已經是除權後的價格，再乘一次 ratio 就錯了。
        `mask = dates < ev_date` 那個嚴格小於就是在管這件事。"""
        df = self._df(["2026-01-01", "2026-01-02"], [100.0, 95.0])
        events = pd.DataFrame({"date": ["2026-01-02"], "ratio": [0.95]})
        out = apply_back_adjustment(df, events)
        self.assertAlmostEqual(out.loc[1, "close"], 95.0)

    def test_the_gap_is_removed_from_the_return_series(self):
        """還原的目的就是這個：除息造成的向下缺口消失，報酬率不再被它扭曲。"""
        df = self._df(["2026-01-01", "2026-01-02"], [100.0, 95.0])
        events = pd.DataFrame({"date": ["2026-01-02"], "ratio": [0.95]})
        out = apply_back_adjustment(df, events)
        self.assertAlmostEqual(out.loc[1, "close"] / out.loc[0, "close"] - 1, 0.0, places=6)

    def test_multiple_events_compound(self):
        df = self._df(["2026-01-01", "2026-01-02", "2026-01-03"], [100.0, 90.0, 85.0])
        events = pd.DataFrame({"date": ["2026-01-02", "2026-01-03"], "ratio": [0.9, 0.9]})
        out = apply_back_adjustment(df, events)
        self.assertAlmostEqual(out.loc[0, "close"], 100.0 * 0.9 * 0.9)
        self.assertAlmostEqual(out.loc[1, "close"], 90.0 * 0.9)
        self.assertAlmostEqual(out.loc[2, "close"], 85.0)

    def test_all_four_price_columns_are_adjusted_together(self):
        """只還原 close 而不還原 open/max/min 的話，四關價（昨高/昨低/今開）
        跟還原後的收盤價會落在兩個不同的尺度上。"""
        df = pd.DataFrame({
            "date": ["2026-01-01", "2026-01-02"],
            "open": [100.0, 95.0], "max": [110.0, 99.0],
            "min": [90.0, 91.0], "close": [100.0, 95.0],
        })
        events = pd.DataFrame({"date": ["2026-01-02"], "ratio": [0.5]})
        out = apply_back_adjustment(df, events)
        for col, before in (("open", 100.0), ("max", 110.0), ("min", 90.0), ("close", 100.0)):
            self.assertAlmostEqual(out.loc[0, col], before * 0.5, msg=col)

    def test_volume_is_untouched(self):
        """還原股價不等比例還原成交量（股數型還原超出本模組範圍）。改動它的話
        OBV 會變成一個既不是原始量、也不是還原量的東西。"""
        df = self._df(["2026-01-01", "2026-01-02"], [100.0, 95.0])
        df["volume"] = [1000.0, 2000.0]
        events = pd.DataFrame({"date": ["2026-01-02"], "ratio": [0.95]})
        out = apply_back_adjustment(df, events)
        self.assertEqual(out["volume"].tolist(), [1000.0, 2000.0])

    def test_adj_factor_is_recorded(self):
        """adj_factor 是「這一列被乘了多少」的稽核欄位，也是呼叫端要把還原價
        換算回實際價時的依據（回測：訊號用還原價、成交損益用實際價）。"""
        df = self._df(["2026-01-01", "2026-01-02"], [100.0, 95.0])
        events = pd.DataFrame({"date": ["2026-01-02"], "ratio": [0.95]})
        out = apply_back_adjustment(df, events)
        self.assertAlmostEqual(out.loc[0, "adj_factor"], 0.95)
        self.assertAlmostEqual(out.loc[1, "adj_factor"], 1.0)

    def test_no_events_leaves_prices_unchanged(self):
        df = self._df(["2026-01-01", "2026-01-02"], [100.0, 95.0])
        out = apply_back_adjustment(df, pd.DataFrame(columns=["date", "ratio"]))
        self.assertEqual(out["close"].tolist(), [100.0, 95.0])

    def test_empty_dataframe_does_not_crash(self):
        empty = pd.DataFrame(columns=["date", "open", "max", "min", "close"])
        self.assertTrue(apply_back_adjustment(empty, pd.DataFrame({"date": [], "ratio": []})).empty)


class TestDetectPriceGaps(unittest.TestCase):
    """還原之後仍然存在的單日跳空——例如減資，TaiwanStockDividendResult 不涵蓋，
    這個函式是唯一的偵測管道（抓出來寫進報告限制欄位，不影響訊號判斷）。"""

    def _df(self, closes):
        return pd.DataFrame({
            "date": [f"2026-01-{i + 1:02d}" for i in range(len(closes))],
            "close": closes,
        })

    def test_flags_a_drop_beyond_the_threshold(self):
        flagged = detect_price_gaps(self._df([100.0, 100.0, 70.0]), threshold=0.20)
        self.assertEqual(flagged["date"].tolist(), ["2026-01-03"])

    def test_flags_a_jump_up_too(self):
        """減資造成的是向上跳空（股數變少、股價變高），不是只有往下。"""
        flagged = detect_price_gaps(self._df([100.0, 140.0]), threshold=0.20)
        self.assertEqual(flagged["date"].tolist(), ["2026-01-02"])

    def test_normal_moves_are_not_flagged(self):
        self.assertTrue(detect_price_gaps(self._df([100.0, 105.0, 98.0])).empty)

    def test_threshold_is_configurable(self):
        df = self._df([100.0, 88.0])
        self.assertTrue(detect_price_gaps(df, threshold=0.20).empty)
        self.assertEqual(len(detect_price_gaps(df, threshold=0.10)), 1)

    def test_reports_the_actual_change(self):
        flagged = detect_price_gaps(self._df([100.0, 70.0]), threshold=0.20)
        self.assertAlmostEqual(float(flagged["pct_change"].iloc[0]), -0.30)


if __name__ == "__main__":
    unittest.main()

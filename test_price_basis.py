"""價格口徑：訊號用還原權息價、成交與損益用實際（未還原）價。

為什麼要分兩種價格：
  - 除權息會在價格序列留下一個向下缺口。均線/MACD/KD 的窗口只要跨過除息日，
    算出來的就是被缺口污染的值——用未還原價回測，量到的是一個不存在的訊號。
  - 但成交價與損益必須是當時**真的能成交**的價格，手續費與證交稅也是照實際
    價收的。拿還原價去算損益，等於假裝你當年是用今天的還原價買到的。

這支測試守的是這條分界線不要被弄混，以及把兩種尺度接起來的那個換算。

線上通知與 Dashboard 維持未還原（2026-12-19 使用者決定），所以回測訊號與線上
訊號對配息股會不一樣——那個差異幅度由 run_paper_backtest 的
--measure-price-basis-diff 量出來寫進報告，不是靠猜。
"""
import pandas as pd
import pytest

import multi_timeframe_check as mtc
import run_paper_backtest as rpb
from backtest.data_fetch import apply_back_adjustment
from stock_core import run_all_indicators


def _daily(n=400, start=100.0, step=0.25, end="2026-12-18"):
    idx = pd.bdate_range(end=end, periods=n)
    base = pd.Series(range(n), dtype=float) * step + start
    return pd.DataFrame({
        "date": [d.strftime("%Y-%m-%d") for d in idx],
        "open": base, "max": base + 1.0, "min": base - 1.0, "close": base,
        "volume": [1000.0 + i for i in range(n)],
    })


# ==================================================================
# 縮放不變性：整個「切片即可、不必逐 as_of 重新還原」的設計都押在這上面
# ==================================================================
class TestScaleInvariance:
    """判讀結論對「價格序列整體乘上一個正的常數」必須不變。

    為什麼這是關鍵：回測是「抓到回測迄日的還原價，再切到 as_of」。那個切片
    相對「只套用 as_of 以前的除權息事件」的正確還原值，剛好每一列都差同一個
    常數（= adj_factor(as_of)）。所以只要結論是尺度不變的，就不需要逐 as_of
    重新還原一次（那會讓回測從幾分鐘變成兩小時）。

    這個性質要是不成立——例如哪天有人加了一條帶絕對價位門檻的規則——回測的
    訊號就會跟「那天真的跑一次」不一樣，而且不會有任何症狀。
    """

    @pytest.mark.parametrize("scale", [0.5, 0.913, 1.37, 2.0])
    def test_conclusions_are_unchanged_by_a_constant_scale(self, scale):
        raw = _daily()
        scaled = raw.copy()
        for col in ("open", "max", "min", "close"):
            scaled[col] = scaled[col] * scale

        base = mtc.evaluate_as_of({"日": run_all_indicators(raw, "日")}, "2026-12-18", "TW", {})
        other = mtc.evaluate_as_of({"日": run_all_indicators(scaled, "日")}, "2026-12-18", "TW", {})

        assert base["最終建議"] == other["最終建議"]
        assert {tf: d["結論"] for tf, d in base["各週期明細"].items()} == \
               {tf: d["結論"] for tf, d in other["各週期明細"].items()}

    def test_the_quoted_numbers_do_change(self):
        """反過來確認這個測試不是恆真：理由/但書裡的價位數字**應該**會變
        （它們是絕對價位）。只有「結論」是尺度不變的，不是整包結果。"""
        raw = _daily()
        scaled = raw.copy()
        for col in ("open", "max", "min", "close"):
            scaled[col] = scaled[col] * 2.0

        base = mtc.evaluate_as_of({"日": run_all_indicators(raw, "日")}, "2026-12-18", "TW", {})
        other = mtc.evaluate_as_of({"日": run_all_indicators(scaled, "日")}, "2026-12-18", "TW", {})
        assert base["收盤"] != other["收盤"]


# ==================================================================
# 還原價 -> 實際尺度的換算
# ==================================================================
class TestAdjFactorRebasing:
    def test_dividing_by_adj_factor_recovers_the_actual_price(self):
        """這是停損價換算回實際尺度的全部根據。"""
        raw = _daily(n=5)
        events = pd.DataFrame({"date": [raw["date"].iloc[3]], "ratio": [0.9]})
        adj = apply_back_adjustment(raw, events)

        for i in range(len(raw)):
            recovered = adj["close"].iloc[i] / adj["adj_factor"].iloc[i]
            assert recovered == pytest.approx(raw["close"].iloc[i])

    def test_adj_factor_of_a_slice_is_the_constant_between_the_two_scales(self):
        """切到 as_of 的還原序列，除以 as_of 那一列的 adj_factor，必須等於
        「只套用 as_of 以前事件」的還原序列。這就是不必逐 as_of 重算的證明。"""
        raw = _daily(n=10)
        all_events = pd.DataFrame({
            "date": [raw["date"].iloc[3], raw["date"].iloc[7]], "ratio": [0.9, 0.95]})
        as_of_idx = 5
        as_of = raw["date"].iloc[as_of_idx]

        sliced = apply_back_adjustment(raw, all_events).iloc[:as_of_idx + 1]
        factor = float(sliced["adj_factor"].iloc[-1])
        rebased = sliced["close"] / factor

        events_up_to_as_of = all_events[all_events["date"] <= as_of]
        correct = apply_back_adjustment(raw.iloc[:as_of_idx + 1], events_up_to_as_of)

        pd.testing.assert_series_equal(
            rebased.reset_index(drop=True), correct["close"].reset_index(drop=True),
            check_names=False)

    def test_helper_returns_one_when_there_is_no_adj_factor_column(self):
        """未還原資料（--signal-price raw、或非台股）沒有這個欄位，換算要
        是 no-op，不是炸掉。"""
        assert rpb._adj_factor(_daily(n=3)) == 1.0

    def test_helper_reads_the_last_row(self):
        df = _daily(n=3)
        df["adj_factor"] = [0.8, 0.9, 0.95]
        assert rpb._adj_factor(df) == pytest.approx(0.95)

    def test_helper_falls_back_to_one_on_nan(self):
        df = _daily(n=2)
        df["adj_factor"] = [1.0, float("nan")]
        assert rpb._adj_factor(df) == 1.0


# ==================================================================
# load_frames 的 adjusted 開關
# ==================================================================
def test_load_frames_defaults_to_unadjusted():
    """線上路徑（通知信、Streamlit 頁面）必須維持未還原——2026-12-19 使用者
    決定不換。預設值跑掉的話，線上訊號會在沒人發現的情況下整批改變。"""
    import inspect

    assert inspect.signature(mtc.load_frames).parameters["adjusted"].default is False


def test_load_frames_adjusted_uses_the_adjusted_fetcher(monkeypatch):
    """adjusted=True 要真的走 fetch_adjusted_daily，不是只是換個參數名。"""
    import backtest.data_fetch as data_fetch

    calls = []

    def fake_adjusted(code, market, start, end, token=""):
        calls.append(("adjusted", code))
        return _daily()

    def fake_raw(*args, **kwargs):
        calls.append(("raw", args[0] if args else None))
        return _daily()

    monkeypatch.setattr(data_fetch, "fetch_adjusted_daily", fake_adjusted)
    monkeypatch.setattr(mtc, "get_stock_data", fake_raw)

    mtc.load_frames("2330", "TW", "", "", "2024-01-01",
                     as_of_date="2026-12-18", adjusted=True)
    assert calls == [("adjusted", "2330")], f"沒有走還原路徑：{calls}"

    calls.clear()
    mtc.load_frames("2330", "TW", "", "", "2024-01-01", as_of_date="2026-12-18")
    assert calls == [("raw", "2330")], f"預設不該走還原路徑：{calls}"

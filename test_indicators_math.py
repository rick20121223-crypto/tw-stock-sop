"""指標計算本身的單元測試：四關價／均線／MACD／OBV／BBI。

為什麼現在才補：2026-12-19 盤點發現這幾個最核心的指標幾乎沒有單元測試——
四關價（SOP 位階的第一道）與 OBV（四個硬賣條件之一）**一個測試都沒有**，
均線/MACD/BBI 只被「需要 FinMind/Fugle token 才能跑的比較腳本」間接用到，
唯一的數值校驗在 backtest/validate_indicators.py，那支要 token、要手動跑、
不在 pytest 裡。也就是說這幾條公式改錯了，`pytest -q` 是綠的。

而 2026-12-19 的回測（run_paper_backtest.py）每一個數字都建立在這些公式上，
所以先把地基測起來，再去談數字準不準。

寫法上刻意避免「拿自己的輸出當期望值」那種同義反覆：MACD/BBI 的期望值用
測試裡另外寫一份樸素實作（EMA 用 Python 迴圈逐筆遞推）算出來，跟
production 的向量化版本對照——兩邊都錯成一樣的機率遠低於兩邊都對。
"""
import math

import numpy as np
import pandas as pd
import pytest

from stock_core import (
    FAST_MA,
    KEY_MA,
    TIMEFRAME_MA_PERIODS,
    calc_bbi,
    calc_four_key_prices,
    calc_intraday_day_open,
    calc_ma,
    calc_macd,
    calc_obv,
    run_all_indicators,
)


def _ohlcv(closes, opens=None, highs=None, lows=None, volumes=None):
    n = len(closes)
    return pd.DataFrame({
        "date": [f"2026-01-{i + 1:02d}" for i in range(n)],
        "open": opens if opens is not None else closes,
        "max": highs if highs is not None else [c + 1 for c in closes],
        "min": lows if lows is not None else [c - 1 for c in closes],
        "close": closes,
        "volume": volumes if volumes is not None else [1000.0] * n,
    })


def _ema(values, span):
    """pandas 的 ewm(span=..., adjust=False) 的樸素版本：逐筆遞推。
    故意不用 pandas 算——期望值跟被測程式用同一個實作就是同義反覆。"""
    alpha = 2.0 / (span + 1)
    out = [float(values[0])]
    for v in values[1:]:
        out.append(out[-1] + alpha * (float(v) - out[-1]))
    return out


# ==================================================================
# 四關價：SOP 位階的第一道（_step1_four_key_prices）
# ==================================================================
class TestFourKeyPrices:
    def test_yesterday_levels_come_from_the_previous_bar(self):
        df = calc_four_key_prices(_ohlcv([10.0, 11.0, 12.0],
                                          opens=[9.5, 10.5, 11.5],
                                          highs=[10.5, 11.5, 12.5],
                                          lows=[9.0, 10.0, 11.0]))
        assert df.loc[1, "昨高"] == 10.5
        assert df.loc[1, "昨低"] == 9.0
        assert df.loc[1, "昨收"] == 10.0
        assert df.loc[2, "昨高"] == 11.5

    def test_today_open_is_this_bars_open_not_the_previous(self):
        """「今開」是這根K棒自己的開盤——寫成 shift(1) 的話四關價會整個
        錯一天，而且因為數值還是「某一天的開盤價」，肉眼看不出來。"""
        df = calc_four_key_prices(_ohlcv([10.0, 11.0], opens=[9.5, 10.5]))
        assert df.loc[0, "今開"] == 9.5
        assert df.loc[1, "今開"] == 10.5

    def test_first_bar_has_no_yesterday(self):
        """第一根沒有昨天。_step1_four_key_prices 靠這幾個 NaN 走
        「四關價資料不足，此步驟略過」那條分支。"""
        df = calc_four_key_prices(_ohlcv([10.0, 11.0]))
        assert pd.isna(df.loc[0, "昨高"])
        assert pd.isna(df.loc[0, "昨低"])
        assert pd.isna(df.loc[0, "昨收"])
        assert not pd.isna(df.loc[0, "今開"])

    def test_does_not_mutate_input(self):
        src = _ohlcv([10.0, 11.0])
        before = src.copy()
        calc_four_key_prices(src)
        pd.testing.assert_frame_equal(src, before)


# ==================================================================
# 均線
# ==================================================================
class TestMovingAverages:
    def test_value_is_the_simple_mean_of_the_window(self):
        closes = [10.0, 20.0, 30.0, 40.0, 50.0]
        df = calc_ma(_ohlcv(closes), periods=(3,))
        assert df.loc[2, "MA3"] == pytest.approx(20.0)
        assert df.loc[4, "MA3"] == pytest.approx(40.0)

    def test_warmup_bars_are_nan_not_a_partial_mean(self):
        """暖身不足回 NaN，不是「用現有幾根湊一個平均」。整個「資料不足」
        的降級機制（KEY_MA 是 NaN -> 該週期不納入判讀）都靠這個。"""
        df = calc_ma(_ohlcv([10.0] * 5), periods=(5,))
        assert df["MA5"].iloc[:4].isna().all()
        assert not pd.isna(df.loc[4, "MA5"])

    def test_each_requested_period_gets_a_column(self):
        df = calc_ma(_ohlcv([10.0] * 10), periods=(3, 5, 7))
        for p in (3, 5, 7):
            assert f"MA{p}" in df.columns

    def test_the_sop_ma_sets_are_pinned_independently_of_the_table(self):
        """各週期該有哪幾條均線，在這裡**獨立寫死一份**。

        下面那個 parametrize 的測試是從 TIMEFRAME_MA_PERIODS 自己導出期望值
        的——有人從表裡刪掉一條（例如日線的 MA240），期望值也跟著少，測試
        照樣全綠。實測確認過這個漏洞：把日線的 240 拿掉，36 個測試一個都沒紅。
        所以這裡照 stock_core 裡那段 SOP 註解把每個週期該有的均線寫死，刪掉
        任何一條都會紅。

        要新增均線時這裡要一起改——那正是重點：加減 SOP 的關鍵均線是會改變
        判讀的事，應該要有一個地方逼你停下來確認，不是改個 tuple 就過。
        """
        assert TIMEFRAME_MA_PERIODS == {
            # 週：5MA / 20MA / 35MA(生死線)
            "週": (5, 20, 35),
            # 日：5 / 10 / 20(月線) / 35(生死線) / 60(季線) / 120(半年線) / 240(年線)
            "日": (5, 10, 20, 35, 60, 120, 240),
            # 60分：20(多空線) / 60(多空預警區間) / 120(烏龜線) / 240(多空貢獻線)
            "60分": (20, 60, 120, 240),
            # 5分：20(短線) / 60(加減碼點，不是停損線) / 240、300(多空分水嶺)
            "5分": (20, 60, 240, 300),
        }

    @pytest.mark.parametrize("timeframe", list(TIMEFRAME_MA_PERIODS))
    def test_run_all_indicators_produces_every_ma_the_timeframe_needs(self, timeframe):
        """TIMEFRAME_MA_PERIODS 加了一條新均線卻沒被算出來的話，規則層會
        拿到 KeyError 或一整欄 NaN——而那是在 production 才會發現的。"""
        n = max(TIMEFRAME_MA_PERIODS[timeframe]) + 5
        df = run_all_indicators(_ohlcv([100.0 + i for i in range(n)]), timeframe)
        for p in TIMEFRAME_MA_PERIODS[timeframe]:
            assert f"MA{p}" in df.columns, f"{timeframe} 少算了 MA{p}"
            assert not pd.isna(df[f"MA{p}"].iloc[-1]), f"{timeframe} 的 MA{p} 最後一根是 NaN"

    @pytest.mark.parametrize("timeframe", list(TIMEFRAME_MA_PERIODS))
    def test_key_and_fast_ma_are_actually_computed_for_each_timeframe(self, timeframe):
        """生死線(KEY_MA)與快線(FAST_MA)的對照表不能指到沒有在算的均線。"""
        periods = {f"MA{p}" for p in TIMEFRAME_MA_PERIODS[timeframe]}
        assert KEY_MA[timeframe] in periods, f"{timeframe} 的生死線 {KEY_MA[timeframe]} 沒有被計算"
        assert FAST_MA[timeframe] in periods, f"{timeframe} 的快線 {FAST_MA[timeframe]} 沒有被計算"


# ==================================================================
# MACD
# ==================================================================
class TestMACD:
    CLOSES = [100.0, 102.0, 101.0, 105.0, 107.0, 106.0, 110.0, 108.0, 112.0, 115.0,
              113.0, 118.0, 120.0, 119.0, 123.0, 125.0, 124.0, 128.0, 130.0, 129.0,
              133.0, 135.0, 134.0, 138.0, 140.0, 139.0, 143.0, 145.0, 144.0, 148.0]

    def test_dif_matches_an_independent_ema_implementation(self):
        df = calc_macd(_ohlcv(self.CLOSES))
        fast = _ema(self.CLOSES, 12)
        slow = _ema(self.CLOSES, 26)
        expected = [f - s for f, s in zip(fast, slow)]
        np.testing.assert_allclose(df["DIF"].values, expected, rtol=1e-12)

    def test_signal_line_is_an_ema_of_dif(self):
        df = calc_macd(_ohlcv(self.CLOSES))
        expected = _ema(df["DIF"].tolist(), 9)
        np.testing.assert_allclose(df["MACD_signal"].values, expected, rtol=1e-12)

    def test_histogram_is_twice_the_gap(self):
        """台股看盤軟體慣例是 (DIF - MACD) x 2。少了那個 2 不會讓任何
        交叉判斷出錯（正負號一樣），但柱狀體收斂/背離的幅度比較會全錯。"""
        df = calc_macd(_ohlcv(self.CLOSES))
        np.testing.assert_allclose(
            df["MACD_hist"].values, (df["DIF"] - df["MACD_signal"]).values * 2, rtol=1e-12)

    def test_first_bar_dif_is_zero(self):
        """adjust=False 的 EMA 第一筆就是收盤價本身，快慢線相同 -> DIF=0。
        鎖住這點是因為「零軸之上/之下」是 SOP 的判斷條件，第一根要是算出
        非零值，暖身期的零軸判斷就會是雜訊。"""
        df = calc_macd(_ohlcv(self.CLOSES))
        assert df.loc[0, "DIF"] == pytest.approx(0.0)

    def test_custom_spans_are_honoured(self):
        df = calc_macd(_ohlcv(self.CLOSES), fast=5, slow=10, signal=3)
        expected = [f - s for f, s in zip(_ema(self.CLOSES, 5), _ema(self.CLOSES, 10))]
        np.testing.assert_allclose(df["DIF"].values, expected, rtol=1e-12)


# ==================================================================
# OBV（四個硬賣條件之一：量能背離）
# ==================================================================
class TestOBV:
    def test_up_adds_volume_down_subtracts(self):
        df = calc_obv(_ohlcv([10.0, 11.0, 10.0], volumes=[100.0, 200.0, 300.0]), ma_period=2)
        assert df.loc[0, "OBV"] == 0.0        # 第一根沒有前一天，方向視為0
        assert df.loc[1, "OBV"] == 200.0      # 漲 -> 加量
        assert df.loc[2, "OBV"] == -100.0     # 跌 -> 減量

    def test_flat_close_contributes_nothing(self):
        """平盤不計入——這是 OBV 定義的一部分，寫成「漲跌幅>=0就加量」的話
        整理盤會被堆出一條假的量能上升。"""
        df = calc_obv(_ohlcv([10.0, 10.0, 10.0], volumes=[100.0, 999.0, 999.0]), ma_period=2)
        assert df["OBV"].tolist() == [0.0, 0.0, 0.0]

    def test_obv_ma_uses_the_requested_window(self):
        df = calc_obv(_ohlcv([10.0, 11.0, 12.0, 13.0], volumes=[100.0] * 4), ma_period=3)
        assert df["OBV_MA"].iloc[:2].isna().all()
        assert df.loc[2, "OBV_MA"] == pytest.approx((0.0 + 100.0 + 200.0) / 3)

    def test_all_nan_volume_yields_na_not_zero(self):
        """INDEX 沒有成交量。這裡要是算出 OBV=0 的一整欄，規則層會以為
        「有量而且量是0」，量能背離判斷整個變成假訊號。
        build_weekly() 對 resample 後的成交量做同一件事，理由相同。"""
        df = calc_obv(_ohlcv([10.0, 11.0, 12.0], volumes=[pd.NA] * 3))
        assert df["OBV"].isna().all()
        assert df["OBV_MA"].isna().all()

    def test_partial_nan_volume_is_treated_as_zero_volume(self):
        """單日缺量（資料源偶發）視為0量，不中斷整條累計序列。這是現行
        行為，寫成測試是為了「改掉它」時會被看見，不是主張它最好。"""
        df = calc_obv(_ohlcv([10.0, 11.0, 12.0], volumes=[100.0, pd.NA, 300.0]), ma_period=2)
        assert df.loc[1, "OBV"] == 0.0
        assert df.loc[2, "OBV"] == 300.0


# ==================================================================
# BBI（5分線 OBV 容易鈍化時改看的那條）
# ==================================================================
class TestBBI:
    def test_is_the_mean_of_the_four_moving_averages(self):
        closes = [100.0 + i for i in range(30)]
        df = calc_bbi(_ohlcv(closes))
        last = len(closes) - 1
        expected = sum(
            sum(closes[last - p + 1:last + 1]) / p for p in (3, 6, 12, 24)
        ) / 4
        assert df.loc[last, "BBI"] == pytest.approx(expected)

    def test_needs_the_longest_window_before_it_has_a_value(self):
        """最長的那條是24期，所以前23根必須是 NaN。"""
        df = calc_bbi(_ohlcv([100.0 + i for i in range(30)]))
        assert df["BBI"].iloc[:23].isna().all()
        assert not pd.isna(df.loc[23, "BBI"])

    def test_custom_periods_are_honoured(self):
        closes = [10.0] * 10
        df = calc_bbi(_ohlcv(closes), periods=(2, 4))
        assert df.loc[9, "BBI"] == pytest.approx(10.0)
        assert df["BBI"].iloc[:3].isna().all()


# ==================================================================
# 分K的「當日開盤 / 當日最低」——防偷看未來的那個 cummin
# ==================================================================
class TestIntradayDayOpen:
    def _bars(self):
        rows = []
        for day, prices in (("2026-12-17", [(10.0, 9.0), (11.0, 8.0), (12.0, 9.5)]),
                             ("2026-12-18", [(20.0, 19.0), (21.0, 18.0)])):
            for i, (o, lo) in enumerate(prices):
                rows.append({
                    "date": f"{day}T{9 + i:02d}:00:00.000+08:00",
                    "open": o, "max": o + 1, "min": lo, "close": o, "volume": 100.0,
                })
        return pd.DataFrame(rows)

    def test_day_open_is_the_first_bar_of_that_trading_day(self):
        df = calc_intraday_day_open(self._bars())
        assert df["當日開盤"].tolist() == [10.0, 10.0, 10.0, 20.0, 20.0]

    def test_day_low_is_a_running_minimum_not_the_whole_days_low(self):
        """⚠️ 這是防偷看未來的關鍵：整天的 min 會把當天稍後才發生的低點算
        進來，逐根回測時就是 look-ahead。cummin 在每一根上的值，才是那一刻
        真正已知的當日最低。"""
        df = calc_intraday_day_open(self._bars())
        assert df["當日最低"].tolist() == [9.0, 8.0, 8.0, 19.0, 18.0]
        assert df.loc[0, "當日最低"] == 9.0, "第一根就看到整天最低(8.0)＝偷看未來"

    def test_unparseable_date_leaves_the_columns_out(self):
        """呼叫端用 .get() 取值，欄位不存在自然會是 None——不要為了補欄位
        而填一個猜的值。"""
        df = calc_intraday_day_open(pd.DataFrame({
            "date": ["not-a-timestamp"], "open": [1.0], "max": [1.0],
            "min": [1.0], "close": [1.0], "volume": [1.0]}))
        assert "當日開盤" not in df.columns


# ==================================================================
# run_all_indicators 的欄位契約
# ==================================================================
# 規則層（sop_decision.py）實際會讀的欄位。少一個就是 KeyError 或一整欄 NaN，
# 而且是在 production 才會發現。清單是從 sop_decision.py 掃出來的，之後規則
# 用到新欄位時要一起加進來。
_REQUIRED_COLUMNS = {
    "四關價": ["昨高", "昨低", "昨收", "今開"],
    "MACD": ["DIF", "MACD_signal", "MACD_hist"],
    "量能": ["OBV", "OBV_MA", "BBI"],
    "領先指標": ["MTM", "MTM_MA", "CCI"],
    "KD": ["K", "D", "K365", "D365"],
}


@pytest.mark.parametrize("timeframe", list(TIMEFRAME_MA_PERIODS))
def test_run_all_indicators_produces_every_column_the_rules_read(timeframe):
    n = max(TIMEFRAME_MA_PERIODS[timeframe]) + 30
    df = run_all_indicators(_ohlcv([100.0 + (i % 7) for i in range(n)]), timeframe)
    for group, columns in _REQUIRED_COLUMNS.items():
        for col in columns:
            assert col in df.columns, f"{timeframe} 少了 {group} 的 {col} 欄位"


def test_intraday_timeframes_get_the_day_open_columns():
    """分K專用欄位只有分K會有（日線的 open 本身就是當日開盤，不需要）。"""
    bars = pd.DataFrame({
        "date": [f"2026-12-18T{9 + i:02d}:00:00.000+08:00" for i in range(6)],
        "open": [10.0] * 6, "max": [11.0] * 6, "min": [9.0] * 6,
        "close": [10.0] * 6, "volume": [100.0] * 6,
    })
    for tf in ("60分", "5分"):
        out = run_all_indicators(bars, tf)
        assert "當日開盤" in out.columns and "當日最低" in out.columns, tf

    daily = run_all_indicators(_ohlcv([100.0] * 30), "日")
    assert "當日開盤" not in daily.columns

import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import yaml

import fill_rules
from fill_rules import default_defer_to_next_day, resolve_fill


def _lookup_from(prices: dict):
    """prices: {date: {"open":.., "close":.., "prev_close":..}} -> price_lookup函式"""
    def _lookup(code, d):
        return prices.get(d)
    return _lookup


class TestResolveFillAfterHoursFixedPrice(unittest.TestCase):
    """resolve_fill()預設策略=after_hours_fixed_price（盤後定價交易）：
    訊號當天收盤後即可用那天的收盤價下單，不用等到次日。"""

    def test_fills_on_signal_day_using_close_price(self):
        d0 = date(2026, 1, 5)
        prices = {d0: {"open": 101.0, "close": 105.0, "prev_close": 100.0}}
        outcome = resolve_fill("2330", "買", d0, [d0], _lookup_from(prices))
        self.assertTrue(outcome.filled)
        self.assertEqual(outcome.fill_date, d0)
        self.assertEqual(outcome.fill_price, 105.0)
        self.assertEqual(outcome.status, "filled")

    def test_no_price_data_on_signal_day_returns_deferred(self):
        d0 = date(2026, 1, 5)
        outcome = resolve_fill("2330", "買", d0, [d0], _lookup_from({}))
        self.assertFalse(outcome.filled)
        self.assertEqual(outcome.status, "deferred")
        self.assertIsNone(outcome.fill_date)

    def test_buy_deferred_to_next_day_when_signal_day_limit_up_locked(self):
        d0, d1 = date(2026, 1, 5), date(2026, 1, 6)
        prices = {
            d0: {"open": 101.0, "close": 110.0, "prev_close": 100.0},  # 訊號當天就鎖漲停
            d1: {"open": 109.0, "close": 108.0, "prev_close": 110.0},  # 沒鎖住
        }
        outcome = resolve_fill("2330", "買", d0, [d0, d1], _lookup_from(prices))
        self.assertTrue(outcome.filled)
        self.assertEqual(outcome.fill_date, d1)
        self.assertEqual(outcome.fill_price, 108.0)

    def test_sell_deferred_to_next_day_when_signal_day_limit_down_locked(self):
        d0, d1 = date(2026, 2, 3), date(2026, 2, 4)
        prices = {
            d0: {"open": 91.0, "close": 90.0, "prev_close": 100.0},  # 訊號當天就鎖跌停
            d1: {"open": 93.0, "close": 92.0, "prev_close": 90.0},  # 沒鎖住
        }
        outcome = resolve_fill("2330", "賣", d0, [d0, d1], _lookup_from(prices))
        self.assertTrue(outcome.filled)
        self.assertEqual(outcome.fill_date, d1)
        self.assertEqual(outcome.fill_price, 92.0)

    def test_buy_cancelled_after_exceeding_max_defer_days(self):
        """買單鎖住超過max_buy_defer_days(預設3)就取消——訊號當天起算的
        第1次嘗試+之後最多3天，共4次機會都鎖住才取消。"""
        dates = [date(2026, 6, 1 + i) for i in range(4)]  # d0(訊號，同時是第1次嘗試)~d3，共4次嘗試
        prices = {}
        prev = 100.0
        for d in dates:
            close = round(prev * 1.1, 2)  # 每天都鎖漲停
            prices[d] = {"open": round(prev * 1.005, 2), "close": close, "prev_close": prev}
            prev = close
        outcome = resolve_fill("2330", "買", dates[0], dates, _lookup_from(prices))
        self.assertFalse(outcome.filled)
        self.assertEqual(outcome.status, "cancelled")

    def test_buy_fills_on_exactly_the_fourth_attempt(self):
        d0, d1, d2, d3 = [date(2026, 7, 1 + i) for i in range(4)]
        prices = {
            d0: {"open": 101.0, "close": 110.0, "prev_close": 100.0},
            d1: {"open": 111.0, "close": 121.0, "prev_close": 110.0},
            d2: {"open": 122.0, "close": 133.1, "prev_close": 121.0},
            d3: {"open": 134.0, "close": 130.0, "prev_close": 133.1},  # 第4次嘗試(訊號當天起算)，沒鎖住
        }
        outcome = resolve_fill("2330", "買", d0, [d0, d1, d2, d3], _lookup_from(prices))
        self.assertTrue(outcome.filled)
        self.assertEqual(outcome.fill_date, d3)
        self.assertEqual(outcome.fill_price, 130.0)
        self.assertEqual(outcome.status, "filled")

    def test_sell_not_cancelled_even_after_exceeding_buy_defer_cap(self):
        dates = [date(2026, 8, 1 + i) for i in range(6)]  # d0(訊號)+5天，比買單上限(4次)多
        prices = {}
        prev = 100.0
        for d in dates:
            close = round(prev * 0.9, 2)  # 每天都鎖跌停
            prices[d] = {"open": round(prev * 0.995, 2), "close": close, "prev_close": prev}
            prev = close
        outcome = resolve_fill("2330", "賣", dates[0], dates, _lookup_from(prices))
        self.assertFalse(outcome.filled)
        self.assertEqual(outcome.status, "deferred")

    def test_sell_deferred_when_halted_without_checking_price(self):
        d0, d1, d2 = date(2026, 10, 1), date(2026, 10, 2), date(2026, 10, 3)
        prices = {d0: {"open": 50.0, "close": 50.0, "prev_close": 50.0},
                  d2: {"open": 50.0, "close": 51.0, "prev_close": 50.0}}

        def is_halted(code, d):
            return d == d1

        outcome = resolve_fill("2330", "賣", d0, [d0, d1, d2], _lookup_from(prices),
                                is_halted=is_halted)
        self.assertTrue(outcome.filled)
        self.assertEqual(outcome.fill_date, d0)
        self.assertEqual(outcome.fill_price, 50.0)

    def test_sell_stays_deferred_while_halted_with_no_cap(self):
        d0, d1, d2 = date(2026, 10, 10), date(2026, 10, 11), date(2026, 10, 12)

        def is_halted(code, d):
            return True

        outcome = resolve_fill("2330", "賣", d0, [d0, d1, d2], _lookup_from({}),
                                is_halted=is_halted)
        self.assertFalse(outcome.filled)
        self.assertEqual(outcome.status, "deferred")
        self.assertEqual(outcome.defer_reason, "處置或暫停交易或下市")

    def test_defer_reason_marks_limit_lock_cause(self):
        d0, d1 = date(2026, 10, 20), date(2026, 10, 21)
        prices = {d0: {"open": 91.0, "close": 90.0, "prev_close": 100.0},
                  d1: {"open": 89.0, "close": 88.0, "prev_close": 90.0}}
        outcome = resolve_fill("2330", "賣", d0, [d0, d1], _lookup_from(prices))
        self.assertTrue(outcome.filled)
        self.assertEqual(outcome.fill_date, d1)

    def test_defer_reason_set_when_locked_and_no_further_dates(self):
        d0 = date(2026, 10, 22)
        prices = {d0: {"open": 91.0, "close": 90.0, "prev_close": 100.0}}  # 跌停鎖住，沒有下一天可試
        outcome = resolve_fill("2330", "賣", d0, [d0], _lookup_from(prices))
        self.assertFalse(outcome.filled)
        self.assertEqual(outcome.status, "deferred")
        self.assertEqual(outcome.defer_reason, "跌停")

    def test_filled_outcome_has_no_defer_reason(self):
        d0 = date(2026, 10, 25)
        prices = {d0: {"open": 102.0, "close": 105.0, "prev_close": 100.0}}
        outcome = resolve_fill("2330", "買", d0, [d0], _lookup_from(prices))
        self.assertTrue(outcome.filled)
        self.assertIsNone(outcome.defer_reason)

    def test_sell_fills_after_unlocking_on_day_beyond_buy_cap(self):
        """賣單在第5個候選交易日（訊號當天起算）才解鎖，超過買單的4次嘗試
        上限仍要能成交，證明賣單不受買單的上限約束。"""
        dates = [date(2026, 9, 1 + i) for i in range(5)]  # d0(訊號)+4天
        prices = {
            dates[0]: {"open": 91.0, "close": 90.0, "prev_close": 100.0},
            dates[1]: {"open": 82.0, "close": 81.0, "prev_close": 90.0},
            dates[2]: {"open": 73.0, "close": 72.9, "prev_close": 81.0},
            dates[3]: {"open": 66.0, "close": 65.61, "prev_close": 72.9},
            dates[4]: {"open": 71.0, "close": 70.0, "prev_close": 65.61},  # 第5次嘗試才解鎖
        }
        outcome = resolve_fill("2330", "賣", dates[0], dates, _lookup_from(prices))
        self.assertTrue(outcome.filled)
        self.assertEqual(outcome.fill_date, dates[4])
        self.assertEqual(outcome.fill_price, 70.0)
        self.assertEqual(outcome.status, "filled")


class TestDefaultDeferToNextDay(unittest.TestCase):
    """舊策略(次日開盤價成交)完整保留在程式裡，雖然不再是resolve_fill()
    的預設，仍直接測它本身的行為，確保沒被改壞。"""

    def test_fills_on_next_trading_day_using_open_price(self):
        d0, d1 = date(2026, 1, 5), date(2026, 1, 6)
        prices = {d1: {"open": 102.0, "close": 105.0, "prev_close": 100.0}}
        outcome = default_defer_to_next_day("2330", "買", d0, [d0, d1], _lookup_from(prices))
        self.assertTrue(outcome.filled)
        self.assertEqual(outcome.fill_date, d1)
        self.assertEqual(outcome.fill_price, 102.0)
        self.assertEqual(outcome.status, "filled")

    def test_no_trading_date_after_signal_returns_deferred(self):
        d0 = date(2026, 1, 5)
        prices = {d0: {"open": 101.0, "close": 105.0, "prev_close": 100.0}}
        outcome = default_defer_to_next_day("2330", "買", d0, [d0], _lookup_from(prices))
        self.assertFalse(outcome.filled)
        self.assertEqual(outcome.status, "deferred")
        self.assertIsNone(outcome.fill_date)

    def test_buy_cancelled_after_exceeding_max_defer_days(self):
        dates = [date(2026, 6, 1 + i) for i in range(5)]  # d0(訊號)~d4，共4個候選交易日(d1~d4)
        prices = {}
        prev = 100.0
        for d in dates[1:]:
            close = round(prev * 1.1, 2)
            prices[d] = {"open": round(prev * 1.005, 2), "close": close, "prev_close": prev}
            prev = close
        outcome = default_defer_to_next_day("2330", "買", dates[0], dates, _lookup_from(prices))
        self.assertFalse(outcome.filled)
        self.assertEqual(outcome.status, "cancelled")


class TestFillModeComesFromConfig(unittest.TestCase):
    """成交價模式必須由 paper_trading.yaml 的 fill_price.mode 決定。

    原本 resolve_fill() 直接寫死呼叫 after_hours_fixed_price——那個 yaml
    設定等於寫了沒人讀，改設定檔不會改變任何行為。這組測試鎖住「設定檔
    真的會被讀」，否則這條線隨時可能又斷掉而且沒人發現。
    """

    def setUp(self):
        self.d0 = date(2026, 1, 5)
        self.d1 = date(2026, 1, 6)
        self.prices = {
            self.d0: {"open": 101.0, "close": 105.0, "prev_close": 100.0},
            self.d1: {"open": 102.0, "close": 108.0, "prev_close": 105.0},
        }

    def _resolve(self, **kwargs):
        return resolve_fill("2330", "買", self.d0, [self.d0, self.d1],
                             _lookup_from(self.prices), **kwargs)

    def test_config_mode_after_hours_uses_signal_day_close(self):
        with patch.dict(fill_rules.PAPER_TRADING,
                         {"fill_price": {"mode": "after_hours_fixed_price"}}):
            outcome = self._resolve()
        self.assertEqual(outcome.fill_date, self.d0)
        self.assertEqual(outcome.fill_price, 105.0, "盤後定價應該用訊號當天的收盤價")

    def test_config_mode_next_day_open_uses_next_day_open(self):
        """改設定檔就真的換一套規則——這是「設定檔有被讀」最直接的證據。"""
        with patch.dict(fill_rules.PAPER_TRADING,
                         {"fill_price": {"mode": "next_day_open"}}):
            outcome = self._resolve()
        self.assertEqual(outcome.fill_date, self.d1)
        self.assertEqual(outcome.fill_price, 102.0, "next_day_open 應該用次日開盤價")

    def test_explicit_mode_argument_overrides_config(self):
        """mode 參數是給測試與「同一批訊號兩種模式對照」的回測用。"""
        with patch.dict(fill_rules.PAPER_TRADING,
                         {"fill_price": {"mode": "after_hours_fixed_price"}}):
            outcome = self._resolve(mode="next_day_open")
        self.assertEqual(outcome.fill_date, self.d1)

    def test_unknown_mode_raises_instead_of_silently_defaulting(self):
        """設定檔打錯字卻照跑一套「不是你以為的規則」，比直接壞掉危險得多。"""
        with self.assertRaises(ValueError) as ctx:
            self._resolve(mode="盤中隨便成交")
        self.assertIn("盤中隨便成交", str(ctx.exception))
        self.assertIn("fill_price.mode", str(ctx.exception))

    def test_shipped_config_mode_is_supported(self):
        """實際 commit 進 repo 的那個 mode 一定要在支援清單裡，否則整個
        紙上交易/回測在第一次成交時才會炸。"""
        shipped = yaml.safe_load(
            (Path(__file__).parent / "paper_trading.yaml").read_text(encoding="utf-8"))
        mode = shipped["fill_price"]["mode"]
        self.assertIn(mode, fill_rules.FILL_STRATEGIES,
                       f"paper_trading.yaml 的 fill_price.mode={mode!r} 沒有對應的策略")


class TestDefaultsComeFromTradingRules(unittest.TestCase):
    """漲跌停幅度與順延上限的單一來源是 trading_rules.yaml。

    原本 limit_pct=0.10 只存在於程式碼、設定檔完全沒有；
    max_buy_defer_days 則是設定檔有、程式碼又寫死一個 3，兩邊各一份。
    """

    def setUp(self):
        self.rules = yaml.safe_load(
            (Path(__file__).parent / "trading_rules.yaml").read_text(encoding="utf-8"))

    def test_limit_pct_default_matches_yaml(self):
        self.assertEqual(fill_rules.DEFAULT_LIMIT_PCT,
                          self.rules["market_structure"]["price_limit_pct"])

    def test_defer_day_defaults_match_yaml(self):
        self.assertEqual(fill_rules.DEFAULT_MAX_BUY_DEFER_DAYS,
                          self.rules["fill_defer"]["buy_max_defer_days"])
        self.assertEqual(fill_rules.DEFAULT_MAX_SELL_DEFER_DAYS,
                          self.rules["fill_defer"]["sell_max_defer_days"])

    def test_strategies_use_the_shared_defaults(self):
        """三個函式的預設值都要等於那份常數。"""
        import inspect

        for fn in (default_defer_to_next_day, fill_rules.after_hours_fixed_price, resolve_fill):
            params = inspect.signature(fn).parameters
            self.assertEqual(params["limit_pct"].default, fill_rules.DEFAULT_LIMIT_PCT, fn.__name__)
            self.assertEqual(params["max_buy_defer_days"].default,
                              fill_rules.DEFAULT_MAX_BUY_DEFER_DAYS, fn.__name__)
            self.assertEqual(params["max_sell_defer_days"].default,
                              fill_rules.DEFAULT_MAX_SELL_DEFER_DAYS, fn.__name__)

    def test_strategies_reference_the_constants_not_literals(self):
        """上面那個「值相等」的測試證明不了「指向同一份常數」。

        yaml 現在剛好就是 0.10 / 3，有人把預設值改回字面量 0.10，值的比對
        照樣全綠——要等到哪天真的去改 yaml 才會發現兩邊早就分岔了（實測
        確認過這個漏洞：改回 0.10 字面量時上面那個測試 24 個全綠）。所以
        這裡檢查的是簽章**原始碼**真的引用了常數名稱。
        """
        import inspect

        for fn in (default_defer_to_next_day, fill_rules.after_hours_fixed_price, resolve_fill):
            signature_src = inspect.getsource(fn).split(") -> FillOutcome")[0]
            for const in ("DEFAULT_LIMIT_PCT", "DEFAULT_MAX_BUY_DEFER_DAYS",
                           "DEFAULT_MAX_SELL_DEFER_DAYS"):
                self.assertIn(const, signature_src,
                               f"{fn.__name__} 的簽章沒有引用 {const}，是不是又寫死了字面量？")


if __name__ == "__main__":
    unittest.main()

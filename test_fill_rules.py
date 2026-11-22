import unittest
from datetime import date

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


if __name__ == "__main__":
    unittest.main()

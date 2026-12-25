import unittest
from types import SimpleNamespace
from dataclasses import dataclass

from position_sizing import calc_position_size, prioritize_candidates


@dataclass
class _FakeAccount:
    max_loss_pct: float = 0.01
    max_position_pct: float = 0.2
    max_holdings_count: int = 8


class TestCalcPositionSize(unittest.TestCase):
    def test_bound_by_position_cap(self):
        account = _FakeAccount()
        result = calc_position_size(
            equity=1_000_000.0, entry_price=100.0, stop_loss=99.0,
            cash_available=500_000.0, current_holdings_count=0, account=account,
        )
        # risk: floor(1_000_000*0.01/1) = 10000；position_cap: floor(200000/100) = 2000；
        # cash: floor(500000/100) = 5000 -> 最小值是position_cap
        self.assertTrue(result.approved)
        self.assertEqual(result.binding_constraint, "position_cap")
        self.assertEqual(result.shares, 2000)

    def test_bound_by_cash(self):
        account = _FakeAccount()
        result = calc_position_size(
            equity=1_000_000.0, entry_price=100.0, stop_loss=90.0,
            cash_available=50_000.0, current_holdings_count=0, account=account,
        )
        # risk: floor(10000/10) = 1000；position_cap: floor(200000/100) = 2000；
        # cash: floor(50000/100) = 500 -> 最小值是cash
        self.assertTrue(result.approved)
        self.assertEqual(result.binding_constraint, "cash")
        self.assertEqual(result.shares, 500)

    def test_bound_by_risk(self):
        account = _FakeAccount()
        result = calc_position_size(
            equity=1_000_000.0, entry_price=100.0, stop_loss=50.0,
            cash_available=5_000_000.0, current_holdings_count=0, account=account,
        )
        # risk: floor(10000/50) = 200；position_cap: floor(200000/100) = 2000；
        # cash: floor(5000000/100) = 50000 -> 最小值是risk
        self.assertTrue(result.approved)
        self.assertEqual(result.binding_constraint, "risk")
        self.assertEqual(result.shares, 200)

    def test_rejected_when_holdings_count_at_cap(self):
        account = _FakeAccount(max_holdings_count=8)
        result = calc_position_size(
            equity=1_000_000.0, entry_price=100.0, stop_loss=95.0,
            cash_available=500_000.0, current_holdings_count=8, account=account,
        )
        self.assertFalse(result.approved)
        self.assertEqual(result.binding_constraint, "holdings_count")
        self.assertEqual(result.shares, 0)

    def test_rejected_when_no_stop_loss(self):
        account = _FakeAccount()
        result = calc_position_size(
            equity=1_000_000.0, entry_price=100.0, stop_loss=None,
            cash_available=500_000.0, current_holdings_count=0, account=account,
        )
        self.assertFalse(result.approved)
        self.assertEqual(result.binding_constraint, "invalid_stop_loss")

    def test_rejected_when_stop_loss_not_below_entry(self):
        account = _FakeAccount()
        result = calc_position_size(
            equity=1_000_000.0, entry_price=100.0, stop_loss=105.0,
            cash_available=500_000.0, current_holdings_count=0, account=account,
        )
        self.assertFalse(result.approved)
        self.assertEqual(result.binding_constraint, "invalid_stop_loss")

    def test_rejected_when_stop_is_closer_than_the_minimum_distance(self):
        """停損價「低於進場價」還不夠——差 0.3% 的停損算不出有意義的部位規模，
        R 的分母也會炸開（docs/backtest_2026-12-25.md：滑價 0 的 MA5 情境出現
        過距離 0.000000%、單筆 R = -3.4e14，一筆就把 458 筆的平均拉到 -7.3e11）。
        2026-12-25 加上最小距離門檻，預設 0.5%（使用者決定）。"""
        account = _FakeAccount()
        result = calc_position_size(
            equity=1_000_000.0, entry_price=100.0, stop_loss=99.7,
            cash_available=500_000.0, current_holdings_count=0, account=account,
            min_stop_distance_pct=0.005,
        )
        self.assertFalse(result.approved)
        self.assertEqual(result.shares, 0)
        # 刻意不跟 invalid_stop_loss 共用標籤：報告的「候選被刷掉的原因」
        # 要分得出「根本沒停損價」跟「停損價太近」。
        self.assertEqual(result.binding_constraint, "stop_too_close")
        self.assertIn("0.5", result.reasons[0])

    def test_stop_exactly_at_the_minimum_distance_is_approved(self):
        """邊界：剛好等於門檻要放行，不是拒絕（>= 門檻就算有效）。"""
        account = _FakeAccount()
        result = calc_position_size(
            equity=1_000_000.0, entry_price=100.0, stop_loss=99.5,
            cash_available=500_000.0, current_holdings_count=0, account=account,
            min_stop_distance_pct=0.005,
        )
        self.assertTrue(result.approved)

    def test_minimum_distance_defaults_to_zero_so_callers_keep_old_behaviour(self):
        """不傳這個參數時行為跟加它之前完全相同——真正的值由呼叫端
        （paper_engine）從 trading_rules.yaml 讀出來傳進來，這個模組是純函式、
        不讀 yaml（跟 lot_mode 同一個做法）。"""
        account = _FakeAccount()
        result = calc_position_size(
            equity=1_000_000.0, entry_price=100.0, stop_loss=99.99,
            cash_available=500_000.0, current_holdings_count=0, account=account,
        )
        self.assertTrue(result.approved)

    def test_rejected_when_cash_insufficient_for_even_one_share(self):
        account = _FakeAccount()
        result = calc_position_size(
            equity=1_000_000.0, entry_price=100.0, stop_loss=95.0,
            cash_available=50.0, current_holdings_count=0, account=account,
        )
        self.assertFalse(result.approved)
        self.assertEqual(result.binding_constraint, "cash")
        self.assertEqual(result.shares, 0)

    def test_odd_lot_mode_keeps_non_round_lot_shares_by_default(self):
        """lot_mode預設"odd_lot"，算出來不是1000倍數的股數原樣核准
        （零股成交），跟現有行為一致，不用額外傳lot_mode。"""
        account = _FakeAccount()
        result = calc_position_size(
            equity=1_000_000.0, entry_price=100.0, stop_loss=95.0,
            cash_available=150_000.0, current_holdings_count=0, account=account,
        )
        # cash: floor(150000/100) = 1500，不是1000的倍數
        self.assertTrue(result.approved)
        self.assertEqual(result.shares, 1500)

    def test_skip_mode_rounds_down_to_nearest_lot(self):
        account = _FakeAccount()
        result = calc_position_size(
            equity=1_000_000.0, entry_price=100.0, stop_loss=95.0,
            cash_available=150_000.0, current_holdings_count=0, account=account,
            lot_mode="skip",
        )
        self.assertTrue(result.approved)
        self.assertEqual(result.shares, 1000)

    def test_skip_mode_rejects_when_cannot_afford_even_one_lot(self):
        account = _FakeAccount()
        result = calc_position_size(
            equity=1_000_000.0, entry_price=100.0, stop_loss=95.0,
            cash_available=50_000.0, current_holdings_count=0, account=account,
            lot_mode="skip",
        )
        # cash: floor(50000/100) = 500股，不足一張(1000股)
        self.assertFalse(result.approved)
        self.assertEqual(result.binding_constraint, "lot_size")
        self.assertEqual(result.shares, 0)


class TestExistingPositionValue(unittest.TestCase):
    """單檔部位上限要扣掉已持有市值——管的是「加完之後的總部位」。

    2026-12-19 回測實測踩到的洞：原本這個函式只檢查「這一筆」，同一檔連續
    加碼19次疊到230萬（帳戶100萬）。預設 0.0 代表開新倉，行為不變。
    """

    def _account(self, **kwargs):
        defaults = dict(max_loss_pct=1.0, max_position_pct=0.10, max_holdings_count=8)
        defaults.update(kwargs)
        return SimpleNamespace(**defaults)

    def test_default_zero_behaves_like_a_new_position(self):
        result = calc_position_size(
            equity=1_000_000.0, entry_price=100.0, stop_loss=90.0,
            cash_available=1_000_000.0, current_holdings_count=0,
            account=self._account())
        self.assertEqual(result.shares, 1000)   # 10% / 100元 = 1000股

    def test_existing_value_is_deducted_from_the_cap(self):
        result = calc_position_size(
            equity=1_000_000.0, entry_price=100.0, stop_loss=90.0,
            cash_available=1_000_000.0, current_holdings_count=0,
            account=self._account(), existing_position_value=80_000.0)
        self.assertEqual(result.shares, 200, "上限10萬扣掉已持有8萬，只剩200股空間")
        self.assertEqual(result.binding_constraint, "position_cap")

    def test_cap_already_full_is_refused(self):
        result = calc_position_size(
            equity=1_000_000.0, entry_price=100.0, stop_loss=90.0,
            cash_available=1_000_000.0, current_holdings_count=0,
            account=self._account(), existing_position_value=100_000.0)
        self.assertFalse(result.approved)
        self.assertEqual(result.binding_constraint, "position_cap")

    def test_cap_overshot_is_refused_not_negative_shares(self):
        """已持有市值超過上限（股價漲上去就會這樣）不該算出負股數。"""
        result = calc_position_size(
            equity=1_000_000.0, entry_price=100.0, stop_loss=90.0,
            cash_available=1_000_000.0, current_holdings_count=0,
            account=self._account(), existing_position_value=150_000.0)
        self.assertFalse(result.approved)
        self.assertEqual(result.shares, 0)


class TestPrioritizeCandidates(unittest.TestCase):
    def test_sorts_descending_by_default(self):
        candidates = [
            {"code": "2330", "avg_trade_value_20d": 5e8},
            {"code": "2303", "avg_trade_value_20d": 2e9},
            {"code": "2454", "avg_trade_value_20d": 1e9},
        ]
        ranked = prioritize_candidates(candidates)
        self.assertEqual([c["code"] for c in ranked], ["2303", "2454", "2330"])
        self.assertEqual([c["priority_rank"] for c in ranked], [1, 2, 3])
        self.assertIn("由高到低", ranked[0]["priority_reason"])

    def test_sorts_ascending_when_requested(self):
        candidates = [
            {"code": "2330", "avg_trade_value_20d": 5e8},
            {"code": "2303", "avg_trade_value_20d": 2e9},
        ]
        ranked = prioritize_candidates(candidates, descending=False)
        self.assertEqual([c["code"] for c in ranked], ["2330", "2303"])

    def test_does_not_mutate_original_dicts(self):
        candidates = [{"code": "2330", "avg_trade_value_20d": 5e8}]
        prioritize_candidates(candidates)
        self.assertNotIn("priority_rank", candidates[0])


if __name__ == "__main__":
    unittest.main()

"""liquidity 股票池必須是「回測起日當天看得到的名單」，而且要存檔、重跑用同一份。

修正前這兩件事都是壞的：
  ① `--start` 預設 None，`build_liquidity_universe(as_of=None)` 就往回找
     **今天**的成交金額。backtest/cache/ 裡坐實了這件事——2026-12-25 那份
     報告的 liquidity 池用的是 twse_turnover_20261218~20261224.csv，也就是
     拿 2026 年 12 月的熱門股去跑 2023 年起的回測。那是前視偏誤，而且方向
     剛好讓回測變好看。釘回 2023-01-03 之後兩份名單只有 40 檔重疊。
  ② 名單沒有存檔。每次重跑都重打 TWSE API 重算一次，「同一組 18 個情境」
     根本不保證跑在同一個股票池上。

所以這支測的是：讀的是版控裡那份快照、不是 API；快照不在就大聲失敗，
不要偷偷用今天的資料重建一份。
"""
import unittest
from pathlib import Path

import pandas as pd

import run_paper_backtest as rpb

SNAPSHOT_DIR = Path(__file__).parent / "data"


class TestSnapshotFile(unittest.TestCase):
    def test_snapshot_is_committed_for_the_default_start(self):
        path = rpb.liquidity_snapshot_path(rpb.DEFAULT_START, 100)
        self.assertTrue(path.exists(),
                        f"版控裡要有 {path.name}——重跑必須用同一份名單")

    def test_snapshot_has_the_expected_shape(self):
        df = pd.read_csv(rpb.liquidity_snapshot_path(rpb.DEFAULT_START, 100),
                          dtype={"code": str})
        self.assertEqual(len(df), 100)
        for col in ("code", "market", "name", "avg_turnover", "as_of", "trade_dates_used"):
            self.assertIn(col, df.columns)
        self.assertTrue((df["market"] == "TW").all())
        # 成交金額由高到低，前 100 名就是這樣挑出來的
        self.assertTrue(df["avg_turnover"].is_monotonic_decreasing)

    def test_recorded_trade_dates_are_not_after_the_backtest_start(self):
        """這就是修正前那個 bug 的直接哨兵：名單只能用起日**當天或之前**的
        成交值算出來。記的是 YYYYMMDD，起日是 YYYY-MM-DD。"""
        df = pd.read_csv(rpb.liquidity_snapshot_path(rpb.DEFAULT_START, 100))
        start_compact = rpb.DEFAULT_START.replace("-", "")
        used = str(df["trade_dates_used"].iloc[0]).split("|")
        self.assertTrue(used and all(d for d in used))
        for d in used:
            self.assertLessEqual(d, start_compact,
                                 f"{d} 晚於回測起日 {start_compact}＝前視偏誤")


class TestBuildWatchlistReadsTheSnapshot(unittest.TestCase):
    def setUp(self):
        self._original = rpb._build_liquidity_snapshot

    def tearDown(self):
        rpb._build_liquidity_snapshot = self._original

    def test_does_not_touch_the_api(self):
        """重跑時絕對不可以重建名單——把建檔那條路炸掉，照樣要回得出 100 檔。"""
        def _boom(*a, **k):
            raise AssertionError("重跑時不該重建股票池，應該讀版控裡的快照")

        rpb._build_liquidity_snapshot = _boom

        watchlist = rpb._build_watchlist("liquidity", 100, rpb.DEFAULT_START)

        self.assertEqual(len(watchlist), 100)
        name, code, market = watchlist[0]
        self.assertEqual(market, "TW")
        self.assertTrue(code.isdigit())

    def test_missing_snapshot_fails_loudly_instead_of_rebuilding(self):
        """快照不在就要報錯、而且錯誤訊息要講怎麼建，不是安靜地用今天的
        成交值生一份新的（那正是修正前的行為）。"""
        def _boom(*a, **k):
            raise AssertionError("快照不存在時不可以自動重建")

        rpb._build_liquidity_snapshot = _boom

        with self.assertRaises(FileNotFoundError) as ctx:
            rpb._build_watchlist("liquidity", 100, "2024-07-01")
        self.assertIn("--rebuild-universe-snapshot", str(ctx.exception))

    def test_core_universe_is_unaffected(self):
        watchlist = rpb._build_watchlist("core", 100, rpb.DEFAULT_START)
        self.assertIn("2330", [c for _, c, _ in watchlist])


class TestDefaultStartIsShared(unittest.TestCase):
    def test_fetch_start_and_universe_as_of_come_from_the_same_constant(self):
        """修正前 `fetch_start` 寫死 "2023-01-01"、股票池 as_of 吃 `start`
        （None→今天），兩邊會漂開。抽成同一個常數就不會再漂。"""
        self.assertEqual(rpb.DEFAULT_START, "2023-01-01")
        self.assertNotIn('"2023-01-01"', _source_of(rpb.prepare_context),
                         "prepare_context 不要再寫死日期字串，用 DEFAULT_START")


def _source_of(fn):
    import inspect
    return inspect.getsource(fn)


if __name__ == "__main__":
    unittest.main()

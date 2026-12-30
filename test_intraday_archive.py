import shutil
import tempfile
import threading
import unittest
import unittest.mock
from pathlib import Path

import pandas as pd

import intraday_archive as ia


def _bars(day: str, times, code_price=100.0):
    """產生一天份的假分K，欄位跟 stock_core.get_intraday_data() 回傳一致
    （high/low 已被 rename 成 max/min）。"""
    return pd.DataFrame({
        "date": [f"{day} {t}" for t in times],
        "open": [code_price] * len(times),
        "max": [code_price + 1] * len(times),
        "min": [code_price - 1] * len(times),
        "close": [code_price + 0.5] * len(times),
        "volume": [1000] * len(times),
    })


class IntradayArchiveTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self._orig_dir = ia.DATA_DIR
        ia.DATA_DIR = self.tmp
        ia.flush()  # 清掉前一個測試可能殘留的緩衝

    def tearDown(self):
        ia.DATA_DIR = self._orig_dir
        ia.flush()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_splits_by_trading_day(self):
        """lookback 帶回來的跨天資料要依交易日拆成一天一個檔（這就是第一次
        執行時的自動回填行為）。"""
        df = pd.concat([
            _bars("2026-11-30", ["09:00:00", "10:00:00"]),
            _bars("2026-12-01", ["09:00:00", "10:00:00"]),
        ], ignore_index=True)
        ia.collect(df, "60分", "2330")
        written = ia.flush()

        self.assertEqual(written["60分"], 2)
        out = ia.archive_dir("60分")
        self.assertTrue((out / "2026-11-30.csv.gz").exists())
        self.assertTrue((out / "2026-12-01.csv.gz").exists())

    def test_timeframe_name_normalised(self):
        """"60分" 與 "60" 要落在同一個目錄，避免存出兩套。"""
        self.assertEqual(ia.archive_dir("60分"), ia.archive_dir("60"))
        self.assertEqual(ia.archive_dir("5分").name, "intraday_5")

    def test_existing_day_is_not_rewritten(self):
        """同一個交易日只寫一次：盤後分K不會變，重寫只會讓 git 每天重存
        整檔。備援排程一天跑三次也不該改到已存在的檔。"""
        ia.collect(_bars("2026-12-01", ["09:00:00"]), "60分", "2330")
        ia.flush()
        target = ia.archive_dir("60分") / "2026-12-01.csv.gz"
        before = target.read_bytes()

        # 第二次用不同內容再存同一天
        ia.collect(_bars("2026-12-01", ["09:00:00"], code_price=999.0), "60分", "2330")
        written = ia.flush()

        self.assertEqual(written["60分"], 0)
        self.assertEqual(target.read_bytes(), before)

    def test_only_raw_bar_columns_are_stored(self):
        """指標欄位不入檔——回測時重算即可，而且指標邏輯一改就過期。"""
        df = _bars("2026-12-01", ["09:00:00"])
        df["MA5"] = 101.0
        df["MACD_DIF"] = 0.3
        ia.collect(df, "60分", "2330")
        ia.flush()

        saved = pd.read_csv(ia.archive_dir("60分") / "2026-12-01.csv.gz")
        self.assertEqual(list(saved.columns), ia.BAR_COLUMNS + ["code"])

    def test_multiple_stocks_share_one_day_file(self):
        ia.collect(_bars("2026-12-01", ["09:00:00"]), "60分", "2330")
        ia.collect(_bars("2026-12-01", ["09:00:00"]), "60分", "2344")
        ia.flush()

        saved = pd.read_csv(ia.archive_dir("60分") / "2026-12-01.csv.gz")
        self.assertEqual(sorted(saved["code"].astype(str).unique()), ["2330", "2344"])

    def test_empty_or_malformed_input_is_ignored(self):
        """存檔是附帶副產品，抓取失敗不該讓當次判讀/通知出錯。"""
        ia.collect(None, "60分", "2330")
        ia.collect(pd.DataFrame(), "60分", "2330")
        ia.collect(pd.DataFrame({"date": ["2026-12-01 09:00:00"]}), "60分", "2330")
        self.assertEqual(ia.flush(), {})

    def test_missing_columns_warn_once_not_silently(self):
        """欄位對不上要留下痕跡（BAR_COLUMNS是照Fugle目前回傳欄位寫死的，
        改版就會整批存不進去），但同一種問題只印一次、不要每檔都印。"""
        ia._warned.clear()
        bad = pd.DataFrame({"date": ["2026-12-01 09:00:00"], "open": [1.0]})

        with unittest.mock.patch("builtins.print") as fake_print:
            ia.collect(bad, "60分", "2330")
            ia.collect(bad, "60分", "2344")
            ia.collect(bad, "60分", "2368")

        self.assertEqual(fake_print.call_count, 1)
        self.assertIn("缺少欄位", fake_print.call_args[0][0])
        self.assertEqual(ia.flush(), {})

    def test_written_file_is_gzip_and_readable(self):
        """新檔一律是 gzip（理由見模組docstring：這些檔要進版控，分K一年
        約40MB），而且 pandas 要能直接依副檔名讀回來。"""
        ia.collect(_bars("2026-12-01", ["09:00:00", "10:00:00"]), "60分", "2330")
        ia.flush()

        target = ia.archive_dir("60分") / "2026-12-01.csv.gz"
        self.assertEqual(target.read_bytes()[:2], b"\x1f\x8b", "不是 gzip 檔")
        saved = pd.read_csv(target)
        self.assertEqual(len(saved), 2)
        self.assertEqual(list(saved.columns), ia.BAR_COLUMNS + ["code"])

    def test_same_content_writes_identical_bytes(self):
        """同樣內容要產生同樣的位元組——gzip 標頭預設會嵌入寫檔時間，沒有
        固定 mtime 的話每天寫出都是新的 blob，進版控後 git 會看成有變動。"""
        ia.collect(_bars("2026-12-01", ["09:00:00"]), "60分", "2330")
        ia.flush()
        first = (ia.archive_dir("60分") / "2026-12-01.csv.gz").read_bytes()

        (ia.archive_dir("60分") / "2026-12-01.csv.gz").unlink()
        ia.collect(_bars("2026-12-01", ["09:00:00"]), "60分", "2330")
        ia.flush()
        second = (ia.archive_dir("60分") / "2026-12-01.csv.gz").read_bytes()

        self.assertEqual(first, second)

    def test_legacy_uncompressed_day_counts_as_existing(self):
        """舊的未壓縮 .csv 仍然算「這天存過了」：還沒跑過遷移的工作目錄
        不該把整段歷史重抓、重寫成 .gz。"""
        out_dir = ia.archive_dir("60分")
        out_dir.mkdir(parents=True, exist_ok=True)
        legacy = out_dir / "2026-12-01.csv"
        legacy.write_text("date,open,max,min,close,volume,code\n", encoding="utf-8")

        ia.collect(_bars("2026-12-01", ["09:00:00"]), "60分", "2330")
        written = ia.flush()

        self.assertEqual(written["60分"], 0)
        self.assertFalse((out_dir / "2026-12-01.csv.gz").exists())
        self.assertEqual(legacy.read_text(encoding="utf-8"),
                          "date,open,max,min,close,volume,code\n")

    def test_flush_clears_buffer(self):
        ia.collect(_bars("2026-12-01", ["09:00:00"]), "60分", "2330")
        ia.flush()
        self.assertEqual(ia.flush(), {})

    def test_collect_is_thread_safe(self):
        """notify_email.py 用 ThreadPoolExecutor 併發跑整份清單，collect()
        會被多執行緒同時呼叫。"""
        codes = [str(2000 + i) for i in range(40)]

        def work(code):
            ia.collect(_bars("2026-12-01", ["09:00:00"]), "60分", code)

        threads = [threading.Thread(target=work, args=(c,)) for c in codes]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        ia.flush()

        saved = pd.read_csv(ia.archive_dir("60分") / "2026-12-01.csv.gz")
        self.assertEqual(len(saved), len(codes))
        self.assertEqual(sorted(saved["code"].astype(str).unique()), sorted(codes))


class CheckLongWiringTest(unittest.TestCase):
    """_check_long() 必須真的把 60分/5分 交給 intraday_archive。

    這是迴歸測試：存檔完全依賴 full_check(include_dataframes=True)，一旦
    有人為了省記憶體把它改回預設 False，存檔會無聲無息停掉、要好幾個月後
    才會發現歷史是斷的（repo 裡已經發生過兩次同類的靜默停擺）。
    """

    def setUp(self):
        self.collected = []
        self._orig_collect = ia.collect
        ia.collect = lambda df, tf, code: self.collected.append((tf, code))

    def tearDown(self):
        ia.collect = self._orig_collect

    def test_passes_include_dataframes_and_collects_short_timeframes(self):
        import notify_email

        captured = {}

        def fake_full_check(code, market, api_token, fugle_api_key, start, **kwargs):
            captured.update(kwargs)
            return {
                "最終建議": "觀望",
                "各週期明細": {},
                "收盤": 100.0,
                "資料日期": "2026-12-01",
                "原始資料": {
                    "日": pd.DataFrame({"x": [1]}),
                    "週": pd.DataFrame({"x": [1]}),
                    "60分": pd.DataFrame({"x": [1]}),
                    "5分": pd.DataFrame({"x": [1]}),
                },
            }

        orig = notify_email.full_check
        notify_email.full_check = fake_full_check
        try:
            (bucket, _close, _date, _breakout, _conflicts, _trial, _key_event,
             err) = notify_email._check_long("2330", "TW", "token", "fugle")
        finally:
            notify_email.full_check = orig

        self.assertIsNone(err)
        self.assertEqual(bucket, "觀望")
        self.assertTrue(captured.get("include_dataframes"),
                        "full_check 必須以 include_dataframes=True 呼叫，否則拿不到分K")
        # 只存短週期：日/週已經由 FinMind 長歷史可重取，不需要另存
        self.assertEqual(sorted(self.collected), [("5分", "2330"), ("60分", "2330")])


if __name__ == "__main__":
    unittest.main()

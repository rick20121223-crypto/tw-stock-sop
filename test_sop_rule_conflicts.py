"""
「平台守住 vs 均線否決加碼」衝突紀錄的測試，兩部分：

1. 偵測條件（_detect_ma_add_conflict）：三個條件同時成立才記一筆，而且
   **不改變任何判讀結論**——這份紀錄是要拿去問老師優先順序的證據，本身
   不可以先替老師決定。
2. 寫檔（sop_rule_conflicts.append_conflicts）：同一天同一檔同一週期只記
   一筆。notify.yml有三個備援cron、同一個交易日會跑好幾次，不去重會像
   signal_log.csv當初那樣累積大量同日重複列。
"""
import pandas as pd
import pytest

import sop_decision as sd
import sop_rule_conflicts as src_conflicts


def _conflict(conclusion="觀望", key_slope="下彎", held=(100.0, "整理平台"),
               second_leg=None):
    latest = pd.Series({"close": 101.0})
    return sd._detect_ma_add_conflict(
        tf="日", latest=latest, conclusion=conclusion, key_col="MA35",
        key_slope=key_slope, held_support=held, second_leg_level=second_leg,
        ma_bias=-1.0, score=0.0, strong_bullish=False, bear_guard_triggered=True)


def _make_df(decline_bars: int = 140, plateau_bars: int = 14) -> pd.DataFrame:
    """先一路陡跌、再貼著前低橫盤的日K。兩個條件要同時成立才跑得到衝突
    偵測：①生死線(MA35)還來不及轉向，維持下彎 → 橫盤段不能太長 ②Step6
    抓到一個被反覆觸碰的整理平台（platform_min_touches=2），且最後
    confirm_bars=3 根收盤都落在支撐上方的容忍帶（tolerance_pct=2%）內。"""
    import numpy as np

    from stock_core import run_all_indicators

    decline = list(np.linspace(170.0, 92.0, decline_bars))
    # 在92附近反覆測試同一個價位帶，最後三根貼著支撐收
    base = [92.0, 94.5, 92.3, 94.0, 92.2, 93.5]
    plateau = (base * 10)[:plateau_bars - 3] + [92.5, 92.6, 92.4]
    prices = decline + plateau
    df = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=len(prices), freq="D"),
        "open": prices,
        "max": [p * 1.01 for p in prices],
        "min": [p * 0.99 for p in prices],
        "close": prices,
        "volume": [10_000_000] * len(prices),
    })
    return run_all_indicators(df, "日")


class TestDetect:
    def test_平台守住加均線下彎加非加碼就記一筆(self):
        row = _conflict()
        assert row is not None
        assert row["timeframe"] == "日"
        assert row["platform_held_level"] == 100.0
        assert row["platform_held_source"] == "整理平台"
        assert row["ma_col"] == "MA35"
        assert row["ma_slope"] == "下彎"
        assert row["conclusion"] == "觀望"

    def test_均線沒下彎就不是衝突(self):
        assert _conflict(key_slope="上揚") is None
        assert _conflict(key_slope="走平") is None

    def test_結論已經是加碼就不是衝突(self):
        """均線沒擋下加碼，兩邊沒打架，沒有要問老師的東西。"""
        assert _conflict(conclusion="加碼") is None

    def test_平台沒守住就不是衝突(self):
        assert _conflict(held=None, second_leg=None) is None

    def test_兩種平台定義任一成立都算並且各自記錄(self):
        """「守住平台」有兩種既有操作化方式，刻意不自己選一個，兩欄都留。"""
        only_step6 = _conflict(held=(100.0, "前低"), second_leg=None)
        assert only_step6["platform_held_level"] == 100.0
        assert only_step6["second_leg_level"] is None

        only_second_leg = _conflict(held=None, second_leg=98.5)
        assert only_second_leg is not None
        assert only_second_leg["platform_held_level"] is None
        assert only_second_leg["platform_held_source"] == ""
        assert only_second_leg["second_leg_level"] == 98.5

    def test_賣出減碼也會被記錄(self):
        """均線裁決權把結論壓到賣出減碼、平台卻還守著，正是最需要問老師的那種案例。"""
        assert _conflict(conclusion="賣出減碼") is not None


class TestDetectDoesNotChangeVerdict:
    def test_衝突偵測不影響conclusion與score(self, monkeypatch):
        """同一份資料，把衝突偵測整個停掉跟開著，結論/分數必須完全一樣。"""
        df = _make_df()
        before = sd.evaluate_timeframe(df, "日")
        monkeypatch.setattr(sd, "_detect_ma_add_conflict", lambda *a, **k: None)
        after = sd.evaluate_timeframe(df, "日")
        assert before.conclusion == after.conclusion
        assert before.score == after.score
        assert before.reasons == after.reasons
        assert before.caveats == after.caveats
        assert before.suggested_exposure == after.suggested_exposure


class TestReachableFromEvaluateTimeframe:
    def test_真實管線跑得到衝突偵測(self):
        """直接呼叫 evaluate_timeframe，確認 ma_add_conflict 這個欄位真的
        會被填上——不然偵測函式寫了也是死碼。"""
        df = _make_df()
        verdict = sd.evaluate_timeframe(df, "日")
        from stock_core import KEY_MA, ma_slope
        assert ma_slope(df, KEY_MA["日"], lookback=3) == "下彎", "測試資料前提不成立：生死線應為下彎"
        assert verdict.ma_add_conflict is not None, (
            f"應該記到一筆衝突，實際結論={verdict.conclusion}、"
            f"但書={verdict.caveats}")
        assert verdict.ma_add_conflict["ma_col"] == "MA35"
        assert verdict.ma_add_conflict["conclusion"] == verdict.conclusion
        assert verdict.conclusion != "加碼"
        # 這筆正是最需要問老師的那種：平台還守著（收盤貼在支撐上方未破），
        # 均線裁決權卻把結論壓成賣出減碼。
        assert verdict.ma_add_conflict["platform_held_level"] is not None

    def test_衝突也會帶進跨週期明細(self):
        """notify_email 是從「各週期明細」取衝突，這條路要通。"""
        df = _make_df()
        verdict = sd.evaluate_timeframe(df, "日")
        result = sd.combine_timeframes({"日": verdict})
        assert result["各週期明細"]["日"]["均線加碼衝突"] == verdict.ma_add_conflict


class TestAppend:
    def test_寫入與讀回(self, tmp_path, monkeypatch):
        monkeypatch.setattr(src_conflicts, "CONFLICTS_FILE", tmp_path / "c.csv")
        row = {**_conflict(), "code": "2330", "name": "台積電", "data_date": "2026-12-05"}
        assert src_conflicts.append_conflicts([row]) == 1
        content = (tmp_path / "c.csv").read_text(encoding="utf-8")
        assert "data_date" in content.splitlines()[0]
        assert "2330" in content
        assert "台積電" in content

    def test_同日同檔同週期只記一筆(self, tmp_path, monkeypatch):
        monkeypatch.setattr(src_conflicts, "CONFLICTS_FILE", tmp_path / "c.csv")
        row = {**_conflict(), "code": "2330", "name": "台積電", "data_date": "2026-12-05"}
        assert src_conflicts.append_conflicts([row]) == 1
        assert src_conflicts.append_conflicts([row]) == 0, "同一天重跑不該重複記"
        assert src_conflicts.append_conflicts([dict(row, data_date="2026-12-08")]) == 1
        assert src_conflicts.append_conflicts([dict(row, timeframe="60分")]) == 1
        assert src_conflicts.append_conflicts([dict(row, code="2303")]) == 1

    def test_同一批裡的重複也會去掉(self, tmp_path, monkeypatch):
        monkeypatch.setattr(src_conflicts, "CONFLICTS_FILE", tmp_path / "c.csv")
        row = {**_conflict(), "code": "2330", "name": "台積電", "data_date": "2026-12-05"}
        assert src_conflicts.append_conflicts([row, dict(row)]) == 1

    def test_空清單不建檔(self, tmp_path, monkeypatch):
        path = tmp_path / "c.csv"
        monkeypatch.setattr(src_conflicts, "CONFLICTS_FILE", path)
        assert src_conflicts.append_conflicts([]) == 0
        assert not path.exists()

    def test_多餘欄位不會寫壞表頭(self, tmp_path, monkeypatch):
        monkeypatch.setattr(src_conflicts, "CONFLICTS_FILE", tmp_path / "c.csv")
        row = {**_conflict(), "code": "2330", "name": "台積電", "data_date": "2026-12-05",
               "不在欄位清單裡的東西": "x"}
        assert src_conflicts.append_conflicts([row]) == 1
        header = (tmp_path / "c.csv").read_text(encoding="utf-8").splitlines()[0]
        assert header == ",".join(src_conflicts.FIELDS)

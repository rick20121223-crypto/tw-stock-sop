"""
跨週期上方均線壓制（加碼否決的跨週期重構 Phase 1，caveat-only）測試。

三部分：
1. yaml 設定：resolved 的 ladder 照老師原話、pending 的不准自己填、老師
   明確排除的均線（60分35MA、日線240MA）不准出現。
2. 偵測層 _detect_overhead_ma_pressure：(b) 的兩個條件、判定用收盤不用盤中
   高、None vs [] 的語意區分。
3. combine 層 _cross_tf_add_pressure：ladder 過濾、缺上層資料誠實降級、
   pending 略過、不 mutate Verdict.caveats、不改最終建議。

設計文件：docs/superpowers/specs/2026-12-12-cross-tf-add-veto-design.md
"""
import pandas as pd
import pytest

import sop_decision as sd
from sop_decision import RULES


def _cfg() -> dict:
    return RULES["entry_rules"]["add_position"]["overhead_ma_pressure"]


class TestYamlConfig:
    def test_設定區塊存在且預設是caveat_only(self):
        cfg = _cfg()
        assert cfg["enabled"] is True
        assert cfg["veto_mode"] == "caveat_only", \
            "本輪只做 caveat-only，downgrade 要等 first_gen_ma (c) 答完＋回測"
        assert cfg["require_above_close"] is True
        assert cfg["require_slope_down"] is True

    def test_五分與六十分的ladder已依老師原話填好(self):
        ladder = _cfg()["scan_ladder"]
        for entry_tf in ("5分", "60分"):
            assert ladder[entry_tf]["status"] == "resolved"
            value = ladder[entry_tf]["value"]
            assert value["60分"] == [60, 120, 240]
            assert value["日"] == [20, 35, 60, 120]

    def test_老師明確排除的均線不在ladder裡(self):
        """60分不設35MA、日線不設240MA——老師 (a) 明講的排除項。"""
        ladder = _cfg()["scan_ladder"]
        for entry_tf in ("5分", "60分"):
            value = ladder[entry_tf]["value"]
            assert 35 not in value["60分"], "老師明確說60分不設35MA"
            assert 240 not in value["日"], "老師明確說日線不設240MA"

    def test_老師沒講的週期留pending不准自己填(self):
        ladder = _cfg()["scan_ladder"]
        for entry_tf in ("日", "週"):
            assert ladder[entry_tf]["status"] == "pending"
            assert ladder[entry_tf]["value"] is None, \
                "(a) 只講了「看5分或60分準備進場」，日線/週線往上掃什麼沒講，不准推"
            assert ladder[entry_tf]["todo"], "pending 必須帶 todo 說明要問老師什麼"

    def test_pending的ladder會進add_position的缺參數清單(self):
        """pending_guard 本來就該把這兩個 entry 算成 add_position 還缺的參數。"""
        missing = sd.collect_pending_entry_params("add_position")
        assert any("overhead_ma_pressure.scan_ladder" in p for p in missing), \
            f"pending 的 ladder 應該被 collect_pending_entry_params 掃到，實際：{missing}"


def _make_df(tf: str, drift: float, n: int = 400) -> pd.DataFrame:
    """造一段單調走勢的合成K線。drift<0 一路跌（均線全在收盤之上且下彎），
    drift>0 一路漲（均線全在收盤之下且上揚）。n=400 是為了讓5分的MA300、
    60分的MA240 都算得出來。"""
    import numpy as np

    from stock_core import run_all_indicators

    prices = list(np.linspace(100.0, 100.0 * (1 + drift), n))
    df = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=n, freq="h"),
        "open": prices,
        "max": [p * 1.005 for p in prices],
        "min": [p * 0.995 for p in prices],
        "close": prices,
        "volume": [10_000_000] * n,
    })
    return run_all_indicators(df, tf)


class TestDetect:
    def test_下跌段的均線全部在收盤之上且下彎就全部算壓制(self):
        df = _make_df("60分", drift=-0.5)
        hits = sd._detect_overhead_ma_pressure(df, "60分", df.iloc[-1], _cfg())
        assert hits, "一路下跌時上方均線應該全數算壓制"
        cols = {h["ma_col"] for h in hits}
        assert {"MA20", "MA60", "MA120", "MA240"} <= cols
        for h in hits:
            assert h["slope"] == "下彎"
            assert h["ma_value"] > h["close"]
            assert h["gap_pct"] > 0, "gap_pct 正值代表均線壓在收盤上方"

    def test_上漲段沒有任何壓制但回空list不是None(self):
        df = _make_df("60分", drift=0.5)
        hits = sd._detect_overhead_ma_pressure(df, "60分", df.iloc[-1], _cfg())
        assert hits == [], "偵測跑過、確認沒壓制 → 空list，不是None"
        assert hits is not None

    def test_均線在上但上揚不算壓制(self):
        """(b) 要求兩個條件同時成立，只有「在上方」不夠。"""
        df = _make_df("60分", drift=0.5)
        latest = df.iloc[-1].copy()
        latest["close"] = float(latest["MA240"]) - 10.0   # 壓到均線之下
        hits = sd._detect_overhead_ma_pressure(df, "60分", latest, _cfg())
        assert all(h["ma_col"] != "MA240" for h in hits), \
            "MA240 雖然在收盤之上，但斜率上揚，不算壓制"

    def test_判定用收盤不是盤中最高價(self):
        """(b)① 盤中一度衝上去又收回來，只要收盤收不過去就算被壓制。"""
        df = _make_df("60分", drift=-0.5)
        latest = df.iloc[-1].copy()
        latest["max"] = float(latest["MA240"]) + 50.0     # 盤中穿過去
        hits = sd._detect_overhead_ma_pressure(df, "60分", latest, _cfg())
        assert any(h["ma_col"] == "MA240" for h in hits), \
            "盤中穿過但收盤沒過，仍須判定為壓制"

    def test_關閉開關回None不是空list(self):
        df = _make_df("60分", drift=-0.5)
        cfg = _cfg()
        cfg["enabled"] = False
        try:
            assert sd._detect_overhead_ma_pressure(df, "60分", df.iloc[-1], cfg) is None
        finally:
            cfg["enabled"] = True

    def test_均線全算不出來回None不是空list(self):
        """資料太短、一條均線都算不出來 → 沒偵測，不是「沒壓制」。"""
        df = _make_df("60分", drift=-0.5, n=10)
        assert sd._detect_overhead_ma_pressure(df, "60分", df.iloc[-1], _cfg()) is None

    def test_verdict帶出這個欄位(self):
        df = _make_df("60分", drift=-0.5)
        verdict = sd.evaluate_timeframe(df, "60分")
        assert verdict.overhead_ma_pressure, "evaluate_timeframe 要把快照帶出來"

    def test_不影響conclusion與score(self):
        """caveat-only 的核心保證：開/關這個偵測，結論與分數必須完全一樣。"""
        df = _make_df("60分", drift=-0.5)
        cfg = _cfg()
        try:
            cfg["enabled"] = True
            on = sd.evaluate_timeframe(df, "60分")
            cfg["enabled"] = False
            off = sd.evaluate_timeframe(df, "60分")
        finally:
            cfg["enabled"] = True
        assert on.conclusion == off.conclusion
        assert on.score == off.score
        assert on.caveats == off.caveats, "偵測層本身不掛caveat，但書是combine層才加"


def _verdict(conclusion="觀望", pressure=None) -> sd.Verdict:
    return sd.Verdict(conclusion=conclusion, confidence="中", score=0.0,
                       reasons=[], caveats=[], overhead_ma_pressure=pressure)


def _hit(tf: str, ma_col: str, gap_pct: float = 3.2) -> dict:
    return {"timeframe": tf, "ma_col": ma_col, "ma_value": 103.2, "close": 100.0,
             "gap_pct": gap_pct, "slope": "下彎"}


class TestCrossTf:
    def test_上層日線有下彎均線壓著就記一筆並生成但書(self):
        verdicts = {
            "日": _verdict(pressure=[_hit("日", "MA35")]),
            "60分": _verdict(pressure=[]),
        }
        out = sd._cross_tf_add_pressure(verdicts, _cfg())
        info = out["依進場週期"]["60分"]
        assert [h["ma_col"] for h in info["pressure"]] == ["MA35"]
        assert info["unverified_tfs"] == []
        assert info["但書"], "命中壓制要生成白話但書"
        assert "不加碼" in info["但書"][0]

    def test_只取ladder列出的均線(self):
        """日線240MA 不在 ladder 裡（老師明確說日線不設240MA），要被過濾掉。"""
        verdicts = {
            "日": _verdict(pressure=[_hit("日", "MA240"), _hit("日", "MA35")]),
            "60分": _verdict(pressure=[]),
        }
        out = sd._cross_tf_add_pressure(verdicts, _cfg())
        cols = [h["ma_col"] for h in out["依進場週期"]["60分"]["pressure"]]
        assert cols == ["MA35"], f"MA240 不該通過 ladder 過濾，實際：{cols}"

    def test_缺上層週期資料要誠實降級不可靜默放行(self):
        """短線進場頁只有60分/5分、沒有日線——不可以當成「沒有壓制」。"""
        verdicts = {"60分": _verdict(pressure=[])}
        out = sd._cross_tf_add_pressure(verdicts, _cfg())
        info = out["依進場週期"]["60分"]
        assert info["unverified_tfs"] == ["日"]
        assert info["但書"], "缺資料也要生成但書"
        assert "無法驗證" in info["但書"][0]

    def test_快照是None也算無法驗證(self):
        """偵測沒跑（None）跟確認沒壓制（[]）不一樣。"""
        verdicts = {"60分": _verdict(pressure=None), "日": _verdict(pressure=None)}
        out = sd._cross_tf_add_pressure(verdicts, _cfg())
        assert "日" in out["依進場週期"]["60分"]["unverified_tfs"]

    def test_ladder還pending的進場週期只記規則未定不生成但書(self):
        verdicts = {"日": _verdict(pressure=[])}
        out = sd._cross_tf_add_pressure(verdicts, _cfg())
        assert out["規則未定週期"] == ["日"]
        assert "日" not in out.get("依進場週期", {}), \
            "pending 是規則未定、不是資料問題，不生成使用者可見但書"

    def test_不限定結論觀望也照記(self):
        verdicts = {
            "日": _verdict(conclusion="賣出減碼", pressure=[_hit("日", "MA35")]),
            "60分": _verdict(conclusion="觀望", pressure=[]),
        }
        out = sd._cross_tf_add_pressure(verdicts, _cfg())
        assert out["依進場週期"]["60分"]["pressure"], \
            "本輪是蒐集與透明，不是否決，不該限定 conclusion"

    def test_關閉開關回空dict(self):
        cfg = _cfg()
        cfg["enabled"] = False
        try:
            assert sd._cross_tf_add_pressure({"60分": _verdict()}, cfg) == {}
        finally:
            cfg["enabled"] = True


class TestCombineIntegration:
    def test_combine結果多出top_level欄位(self):
        verdicts = {
            "日": _verdict(pressure=[_hit("日", "MA35")]),
            "60分": _verdict(pressure=[]),
        }
        result = sd.combine_timeframes(verdicts)
        assert "跨週期加碼壓制" in result

    def test_但書進了各週期明細(self):
        verdicts = {
            "日": _verdict(pressure=[_hit("日", "MA35")]),
            "60分": _verdict(pressure=[]),
        }
        result = sd.combine_timeframes(verdicts)
        assert any("不加碼" in c for c in result["各週期明細"]["60分"]["但書"])

    def test_不可以mutate_verdict的caveats(self):
        """detail[tf]["但書"] 跟 Verdict.caveats 本來是同一個list物件，
        combine 層必須重新綁新list，不可以 append。"""
        v60 = _verdict(pressure=[])
        verdicts = {"日": _verdict(pressure=[_hit("日", "MA35")]), "60分": v60}
        sd.combine_timeframes(verdicts)
        assert v60.caveats == [], \
            f"Verdict.caveats 被 combine 層污染了：{v60.caveats}"

    def test_最終建議完全不變(self):
        """caveat-only 的核心保證。"""
        verdicts = {
            "日": _verdict(conclusion="加碼", pressure=[_hit("日", "MA35")]),
            "60分": _verdict(conclusion="加碼", pressure=[]),
        }
        cfg = _cfg()
        try:
            cfg["enabled"] = True
            on = sd.combine_timeframes(verdicts)["最終建議"]
            cfg["enabled"] = False
            off = sd.combine_timeframes(verdicts)["最終建議"]
        finally:
            cfg["enabled"] = True
        assert on == off, f"最終建議被改變了：{on!r} vs {off!r}"
        assert sd.classify_final(on) == sd.classify_final(off)

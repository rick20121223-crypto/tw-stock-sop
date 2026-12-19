"""
跨週期上方均線壓制（加碼否決的跨週期重構 Phase 1，caveat-only）測試。

三部分：
1. yaml 設定：resolved 的 ladder 依2026-12-10老師說明整理填好、pending 的
   不准自己填、老師明確排除的均線（60分35MA、日線240MA）不准出現。
2. 偵測層 _detect_overhead_ma_pressure：(b) 的兩個條件、判定用收盤不用盤中
   高、None vs [] 的語意區分、斜率算不出來(indeterminate)不可靜默當沒壓制。
3. combine 層 _cross_tf_add_pressure：ladder 過濾、缺上層資料誠實降級、
   pending 略過、不 mutate Verdict.caveats、不改最終建議（含單週期路徑）。

設計文件：docs/superpowers/specs/2026-12-12-cross-tf-add-veto-design.md
"""
import pandas as pd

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

    def test_五分與六十分的ladder已依課程整理填好(self):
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

    def test_老師沒講的題目留pending不准自己填(self):
        """2026-12-13：原本守的「日/週 往上掃什麼」已由老師答掉（見
        TestDailyLadder），scan_ladder 四個 rung 現在全部 resolved。這個測試
        改守剩下的兩題——它們才是現在「老師沒講」的部分。"""
        cfg = _cfg()
        # 2026-12-19：overhead_ma_pressure 這一區的兩題**都已經問到答案**
        # （5分要掃自己週期／盤中原則上不掃到週線），所以這裡沒有 pending 可守了。
        # 反過來守「結案的不准被清空回 null」——那等於悄悄把老師的答案丟掉。
        for key in ("scan_own_timeframe_pending", "scan_intraday_to_weekly_pending"):
            assert cfg[key]["status"] == "resolved", f"{key} 已結案"
            assert cfg[key]["value"] is not None, f"{key} 結案了就不該是 null"

    def test_scan_ladder四個rung全部結案(self):
        """5分/60分 由 2026-12-10 的說明結案，日/週 由 2026-12-13 的說明結案。"""
        ladder = _cfg()["scan_ladder"]
        assert set(ladder) == {"5分", "60分", "日", "週"}
        for entry_tf, entry in ladder.items():
            assert entry["status"] == "resolved", f"{entry_tf} 應已結案"
            assert entry["value"] is not None, f"{entry_tf} 結案了就不該是 null"

    def test_pending的ladder會進add_position的缺參數清單(self):
        """pending_guard 本來就該把這兩個 entry 算成 add_position 還缺的參數。"""
        missing = sd.collect_pending_entry_params("add_position")
        # 2026-12-19：這一區兩題都結案了，都不該再出現在缺漏清單裡。
        for key in ("scan_own_timeframe_pending", "scan_intraday_to_weekly_pending"):
            assert not any(key in p for p in missing), \
                f"{key} 已結案，不該還在缺漏清單裡，實際：{missing}"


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
        hits, indeterminate = sd._detect_overhead_ma_pressure(df, "60分", df.iloc[-1], _cfg())
        assert hits, "一路下跌時上方均線應該全數算壓制"
        cols = {h["ma_col"] for h in hits}
        assert {"MA20", "MA60", "MA120", "MA240"} <= cols
        for h in hits:
            assert h["slope"] == "下彎"
            assert h["ma_value"] > h["close"]
            assert h["gap_pct"] > 0, "gap_pct 正值代表均線壓在收盤上方"
        assert indeterminate == [], "400根K棒夠算所有均線的斜率，不該有算不出來的"

    def test_上漲段沒有任何壓制但回空list不是None(self):
        df = _make_df("60分", drift=0.5)
        hits, indeterminate = sd._detect_overhead_ma_pressure(df, "60分", df.iloc[-1], _cfg())
        assert hits == [], "偵測跑過、確認沒壓制 → 空list，不是None"
        assert hits is not None
        assert indeterminate == []

    def test_均線在上但上揚不算壓制(self):
        """(b) 要求兩個條件同時成立，只有「在上方」不夠。"""
        df = _make_df("60分", drift=0.5)
        latest = df.iloc[-1].copy()
        latest["close"] = float(latest["MA240"]) - 10.0   # 壓到均線之下
        hits, _indeterminate = sd._detect_overhead_ma_pressure(df, "60分", latest, _cfg())
        assert all(h["ma_col"] != "MA240" for h in hits), \
            "MA240 雖然在收盤之上，但斜率上揚，不算壓制"

    def test_判定用收盤不是盤中最高價(self):
        """(b)① 盤中一度衝上去又收回來，只要收盤收不過去就算被壓制。"""
        df = _make_df("60分", drift=-0.5)
        latest = df.iloc[-1].copy()
        latest["max"] = float(latest["MA240"]) + 50.0     # 盤中穿過去
        hits, _indeterminate = sd._detect_overhead_ma_pressure(df, "60分", latest, _cfg())
        assert any(h["ma_col"] == "MA240" for h in hits), \
            "盤中穿過但收盤沒過，仍須判定為壓制"

    def test_關閉開關回None不是空list(self):
        df = _make_df("60分", drift=-0.5)
        cfg = _cfg()
        cfg["enabled"] = False
        try:
            hits, indeterminate = sd._detect_overhead_ma_pressure(df, "60分", df.iloc[-1], cfg)
            assert hits is None
            assert indeterminate is None
        finally:
            cfg["enabled"] = True

    def test_均線全算不出來回None不是空list(self):
        """資料太短、一條均線都算不出來 → 沒偵測，不是「沒壓制」。"""
        df = _make_df("60分", drift=-0.5, n=10)
        hits, indeterminate = sd._detect_overhead_ma_pressure(df, "60分", df.iloc[-1], _cfg())
        assert hits is None
        assert indeterminate is None

    def test_斜率算不出來的均線進indeterminate不是靜默排除(self):
        """2026-12-13修正：MA240剛好算得出均線值、但lookback不夠算斜率時
        （242根K棒），不可以被靜默排除在hits之外、卻什麼痕跡都不留——必須
        進indeterminate，讓呼叫端知道「這條均線沒驗證過」而不是「沒壓制」。
        243根時lookback夠了，MA240才會真的出現在hits或被判定非壓制。"""
        df = _make_df("60分", drift=-0.5, n=242)
        hits, indeterminate = sd._detect_overhead_ma_pressure(df, "60分", df.iloc[-1], _cfg())
        assert "MA240" not in {h["ma_col"] for h in hits}, \
            "242根K棒時MA240的斜率算不出來，不該出現在hits裡"
        assert "MA240" in {h["ma_col"] for h in indeterminate}, \
            "MA240 算得出均線值且在收盤之上，但斜率資料不足，應該進indeterminate"
        for h in indeterminate:
            assert h["slope"] == "資料不足"
            assert h["ma_value"] > h["close"], "indeterminate只收「均線>收盤」那些"

        df2 = _make_df("60分", drift=-0.5, n=243)
        hits2, indeterminate2 = sd._detect_overhead_ma_pressure(df2, "60分", df2.iloc[-1], _cfg())
        assert "MA240" in {h["ma_col"] for h in hits2}, \
            "243根K棒時MA240的斜率算得出來，應該正常進hits"
        assert "MA240" not in {h["ma_col"] for h in indeterminate2}

    def test_verdict帶出這個欄位(self):
        df = _make_df("60分", drift=-0.5)
        verdict = sd.evaluate_timeframe(df, "60分")
        assert verdict.overhead_ma_pressure, "evaluate_timeframe 要把快照帶出來"
        assert verdict.overhead_ma_pressure_indeterminate == [], \
            "400根K棒不該有算不出斜率的均線"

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
        """2026-12-13：scan_ladder 四個 rung 現在全部 resolved，production 設定
        裡已經沒有 pending 的 rung 可用。但這個機制仍然要能運作（下次又冒出
        老師沒講的週期時會用到），所以改用注入一個合成的 pending rung 來測，
        不依賴 production 設定剛好有一條還沒結案。"""
        cfg = dict(_cfg())
        cfg["scan_ladder"] = {"日": {"value": None, "status": "pending", "todo": "x"}}
        out = sd._cross_tf_add_pressure({"日": _verdict(pressure=[])}, cfg)
        assert out["規則未定週期"] == ["日"]
        assert "日" not in out.get("依進場週期", {}), \
            "pending 是規則未定、不是資料問題，不生成使用者可見但書"

    def test_已結案但沒有上層可掃不算規則未定(self):
        """value={} vs value=None 的分野：前者是「確認沒有上層」（週線），
        後者才是「還沒問老師」。用注入式 cfg 直接釘住這個分野本身。"""
        cfg = dict(_cfg())
        cfg["scan_ladder"] = {"週": {"value": {}, "status": "resolved"}}
        out = sd._cross_tf_add_pressure({"週": _verdict(pressure=[])}, cfg)
        assert out.get("規則未定週期", []) == [], \
            "value={} 是已結案，不該被當成規則未定"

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
        """caveat-only 的核心保證。兩個combine模式都要驗——只測預設的
        day_60m_primary會漏掉legacy模式單靠yaml改壞的風險（見2026-12-13
        補的sibling測試test_最終建議完全不變_兩個combine模式都要驗）。"""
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

    def test_最終建議完全不變_兩個combine模式都要驗(self):
        """2026-12-13新增（授權extra 8）：上面那條測試只測了預設的
        day_60m_primary模式，等於caveat-only的保證沒有擋到「只改yaml的
        combine_timeframes_mode.mode就讓結論跟著變」這種回歸。兩個模式都要
        驗 enabled on/off 的最終建議完全一致。"""
        verdicts = {
            "日": _verdict(conclusion="加碼", pressure=[_hit("日", "MA35")]),
            "60分": _verdict(conclusion="加碼", pressure=[]),
        }
        cfg = _cfg()
        mode_cfg = RULES["watch_rules"]["combine_timeframes_mode"]
        original_mode = mode_cfg.get("mode")
        try:
            for mode in ("legacy", "day_60m_primary"):
                mode_cfg["mode"] = mode
                cfg["enabled"] = True
                on = sd.combine_timeframes(verdicts)["最終建議"]
                cfg["enabled"] = False
                off = sd.combine_timeframes(verdicts)["最終建議"]
                assert on == off, f"模式={mode} 最終建議被改變了：{on!r} vs {off!r}"
                assert sd.classify_final(on) == sd.classify_final(off)
        finally:
            cfg["enabled"] = True
            mode_cfg["mode"] = original_mode

    def test_單週期也會跑跨週期壓制hook(self):
        """2026-12-13修正：原本len(verdicts)==1的早退路徑在mode分派與
        _cross_tf_add_pressure hook之前就return掉了，等於單週期（資料最少、
        最該誠實降級的情形）反而完全沒機會掛「無法驗證」但書。
        實際案例：pages/1_短線進場.py 兩個intraday抓取有一個落空時就會
        只剩一個週期，走到這條。"""
        verdicts = {"60分": _verdict(conclusion="觀望", pressure=[])}
        result = sd.combine_timeframes(verdicts)
        assert "跨週期加碼壓制" in result, \
            "單週期路徑也該產生跨週期加碼壓制欄位（ladder要掃日線但沒資料）"
        info = result["跨週期加碼壓制"]["依進場週期"]["60分"]
        assert info["unverified_tfs"] == ["日"]
        assert any("無法驗證" in c for c in result["各週期明細"]["60分"]["但書"])

    def test_單週期路徑最終建議仍是verdict的conclusion(self):
        """Fix 3 的硬性約束：單週期路徑的「最終建議」必須還是
        verdicts[only_tf].conclusion 本身，一個字不能多也不能少——不能因為
        掛了hook就被改寫成帶括號附註或別的字串。"""
        v = _verdict(conclusion="加碼", pressure=[])
        result = sd.combine_timeframes({"60分": v})
        assert result["最終建議"] == "加碼"
        assert result["最終建議"] == v.conclusion

    def test_單週期路徑不mutate_verdict的caveats(self):
        """跟多週期路徑同樣的硬性約束，單週期路徑也不能把但書append回
        Verdict.caveats本身。"""
        v = _verdict(conclusion="觀望", pressure=[])
        sd.combine_timeframes({"60分": v})
        assert v.caveats == [], f"單週期路徑污染了Verdict.caveats：{v.caveats}"

    def test_單週期路徑開關關閉時結論不變(self):
        """單週期路徑補跑hook後，caveat-only的保證一樣要在這條路徑上成立：
        enabled on/off 最終建議必須完全一樣。"""
        v = _verdict(conclusion="加碼", pressure=[])
        cfg = _cfg()
        try:
            cfg["enabled"] = True
            on = sd.combine_timeframes({"60分": v})["最終建議"]
            cfg["enabled"] = False
            off = sd.combine_timeframes({"60分": v})["最終建議"]
        finally:
            cfg["enabled"] = True
        assert on == off == "加碼"


# ==================================================================
# 2026-12-13：使用者提供老師對「日線進場往上掃什麼」的說明後，日線與週線
# 的 ladder 從 pending 改為 resolved。老師原話整理：
#   ①同週期：日線由小到大掃 20MA → 35MA(生死線) → 60MA(季線) → 120MA(半年線)
#     （10MA可剔除、日線不設240MA），另外還要往左掃平台/頸線/缺口
#   ②跨週期：往上只掃週線的 5/20/35MA 三條
#   ③月線不用掃——「日線其實就是決定的線」
# ==================================================================
class TestDailyLadder:
    def test_日線ladder已填入且含週線三條(self):
        entry = _cfg()["scan_ladder"]["日"]
        assert entry["status"] == "resolved"
        assert entry["value"]["日"] == [20, 35, 60, 120], "日線同週期：20→35→60→120MA"
        assert entry["value"]["週"] == [5, 20, 35], "跨週期只掃週線5/20/35三條"

    def test_日線ladder不含老師剔除的均線(self):
        value = _cfg()["scan_ladder"]["日"]["value"]
        assert 10 not in value["日"], "老師說日線10MA可剔除"
        assert 240 not in value["日"], "老師說日線不設240MA"

    def test_週線是最上層沒有更上層可掃(self):
        """老師明確說月線不用掃，所以週線的上層掃描是空的（不是 pending）。"""
        entry = _cfg()["scan_ladder"]["週"]
        assert entry["status"] == "resolved"
        assert entry["value"] == {}, "週線之上沒有要掃的週期（月線不用掃）"

    def test_週線的空ladder不可被當成規則未定(self):
        """value={} 是「已確認沒有上層」，value=None 才是「規則未定」。
        兩者混在一起的話，週線會被誤報成還沒問老師。"""
        verdicts = {"週": _verdict(pressure=[])}
        out = sd._cross_tf_add_pressure(verdicts, _cfg())
        assert "週" not in out.get("規則未定週期", []), \
            "週線已結案（月線不用掃），不該再出現在規則未定清單"

    def test_日線進場會掃到週線的壓制(self):
        verdicts = {
            "日": _verdict(pressure=[]),
            "週": _verdict(pressure=[_hit("週", "MA5"), _hit("週", "MA20")]),
        }
        out = sd._cross_tf_add_pressure(verdicts, _cfg())
        cols = [h["ma_col"] for h in out["依進場週期"]["日"]["pressure"]]
        assert cols == ["MA5", "MA20"], f"週線5MA/20MA都該算壓制，實際：{cols}"

    def test_日線進場缺週線資料要誠實降級(self):
        """只有日線、沒有週線時，不可以當成「上層沒有壓制」。"""
        verdicts = {"日": _verdict(pressure=[])}
        out = sd._cross_tf_add_pressure(verdicts, _cfg())
        assert out["依進場週期"]["日"]["unverified_tfs"] == ["週"]
        assert any("無法驗證" in c for c in out["依進場週期"]["日"]["但書"])

    def test_日線的240MA快照會被ladder擋掉(self):
        """偵測層掃全部均線（含240MA），ladder 負責擋掉老師排除的那條。"""
        verdicts = {
            "日": _verdict(pressure=[_hit("日", "MA240"), _hit("日", "MA60")]),
            "週": _verdict(pressure=[]),
        }
        out = sd._cross_tf_add_pressure(verdicts, _cfg())
        cols = [h["ma_col"] for h in out["依進場週期"]["日"]["pressure"]]
        assert cols == ["MA60"], f"MA240 不該通過 ladder，實際：{cols}"


# ==================================================================
# 2026-12-13（第二批）：使用者提供老師對「5分進場要不要掃自己週期」的說明
# ——要掃，而且順序是 20MA ➔ 60MA ➔ 240~300MA 三道關卡：
#   5分20MA   先行試單門檻（搶反彈/積極試單先看它站不站得穩）
#   5分60MA   近端加減碼關卡（連它也站穩＝短線轉折成型）
#   5分240~300MA 浮動多空區間／近端大天花板（還壓在上方且測試沒站上去就是反壓）
# 語意剛好對上本偵測器：只記「在收盤之上且下彎」的均線＝還沒突破的關卡。
# ==================================================================
class TestMin5OwnTimeframe:
    def test_五分ladder含自己週期三道關卡(self):
        value = _cfg()["scan_ladder"]["5分"]["value"]
        assert value["5分"] == [20, 60, 240, 300], \
            "老師：5分進場先掃自己週期的 20MA → 60MA → 240~300MA"

    def test_五分仍保留往上掃60分與日線(self):
        """新增自己週期不可以把原本的跨週期 rung 擠掉。"""
        value = _cfg()["scan_ladder"]["5分"]["value"]
        assert value["60分"] == [60, 120, 240]
        assert value["日"] == [20, 35, 60, 120]

    def test_自己週期的pending已結案(self):
        assert _cfg()["scan_own_timeframe_pending"]["status"] == "resolved"

    def test_五分進場會掃到自己週期的壓制(self):
        verdicts = {
            "5分": _verdict(pressure=[_hit("5分", "MA20"), _hit("5分", "MA300")]),
            "60分": _verdict(pressure=[]),
            "日": _verdict(pressure=[]),
        }
        out = sd._cross_tf_add_pressure(verdicts, _cfg())
        cols = [h["ma_col"] for h in out["依進場週期"]["5分"]["pressure"]]
        assert cols == ["MA20", "MA300"], f"5分自己的20MA/300MA都該算，實際：{cols}"


class TestMaLabelMapping:
    """2026-12-13：老師答出 T 標籤的意義與各週期的均線設定。
    T ＝ 該週期的 MA 根數，直接對應、沒有換算公式；35T 與 60T 是兩條
    獨立的線（日線上 35T＝生死線、60T＝季線）。"""

    def test_teacher_label_to_program已結案(self):
        entry = RULES["entry_rules"]["ma_naming"]["teacher_label_to_program"]
        assert entry["status"] == "resolved"
        assert entry["value"], "結案了就要有 value"

    def test_不再卡住試單與加碼(self):
        for rule in ("trial", "add_position"):
            missing = sd.collect_pending_entry_params(rule)
            assert not any("teacher_label_to_program" in m for m in missing), \
                f"{rule} 不該還被這題卡著，實際：{missing}"

    def test_老師的週期設定與repo算的均線對照(self):
        """週線與5分完全一致；日線 repo 多算的 5/10/240 各有獨立用途
        （FAST_MA / second_gate_ma / YEAR_MA 標示），不是這題的矛盾。"""
        from stock_core import TIMEFRAME_MA_PERIODS
        assert set(TIMEFRAME_MA_PERIODS["週"]) == {5, 20, 35}
        assert set(TIMEFRAME_MA_PERIODS["5分"]) == {20, 60, 240, 300}
        assert {20, 35, 60, 120} <= set(TIMEFRAME_MA_PERIODS["日"])


class TestDailyMa10Resolved:
    """2026-12-13：10MA 矛盾結案。老師第三次一致表態「日線剔除10MA、
    核心是20/35/60/120」，所以日線壓制掃描不含 10MA 是對的。"""

    def test_矛盾已結案(self):
        entry = (RULES["pending_questions"]["existing_rules"]
                 ["daily_ma10_in_overhead_scan"])
        assert entry["status"] == "resolved"
        assert entry["value"], "結案了就要有 value"

    def test_日線壓制掃描維持不含10MA(self):
        assert 10 not in _cfg()["scan_ladder"]["日"]["value"]["日"]

    def test_second_gate_ma仍是獨立未決的另一件事(self):
        """老師說的是「核心均線清單」，沒說「不要用10MA當第二關加分」。
        那條計分規則要動會改 ma_bias→score→結論，必須走對照開關＋回測。"""
        assert RULES["indicators"]["ma_step"]["second_gate_ma"] == "MA10", \
            "這條不該因為10MA結案就被順手拿掉——它是另一件要回測的事"


class TestDailyMtmResolved:
    """2026-12-13：daily_mtm_unused 結案。日線MTM是第三代先行/轉折指標，
    只抓高檔與低檔的早期轉折，不看長線大趨勢。這題**只記答案、不改行為**，
    所以這組測試守的是「行為真的沒被順手改掉」。"""

    def test_問題已結案(self):
        entry = RULES["entry_rules"]["ma_naming"]["daily_mtm_unused"]
        assert entry["status"] == "resolved"
        assert entry["value"]

    def test_不再卡住試單與加碼(self):
        for rule in ("trial", "add_position"):
            assert not any("daily_mtm_unused" in m
                           for m in sd.collect_pending_entry_params(rule))

    def test_日線還沒被加進MTM適用週期(self):
        """用途①②③任何一個要生效都得先把日線加進去，而那會改結論、必須
        先回測。結案只是記下答案，不是授權改行為。"""
        assert RULES["indicators"]["mtm"]["applicable_timeframes"] == ["60分"], \
            "加日線會改結論，要走回測流程，不可因為這題結案就順手加"

    def test_多方鏡像仍維持關閉(self):
        """用途③（多頭回檔MTM翻正＝加碼點）已實作過並被回測否決。
        ⚠️ 但那次測的是「60分＋零軸之下＋無趨勢閘門」，老師講的是
        「日線＋MACD零軸之上＋均線有守」——條件幾乎相反，不等於老師錯。
        要重測是另一件事，在重測有結果之前維持關閉。"""
        cfg = RULES["indicators"]["mtm_low_golden_cross"]
        assert cfg["enabled"] is False
        assert cfg["applicable_timeframes"] == ["60分"]
        assert cfg["require_below_zero"] is True, \
            "這正是跟老師條件相反的那個過濾，保留著才看得出差異"


class TestIntradayToWeeklyResolved:
    """2026-12-19：scan_intraday_to_weekly_pending 結案。答案是
    **原則上不用掃到週線**，盤中進場掃到日線就夠——也就是現行行為是對的，
    零行為變更。兩個例外是情境式的，不是靜態 ladder 表達得了的東西。"""

    def test_已結案(self):
        entry = _cfg()["scan_intraday_to_weekly_pending"]
        assert entry["status"] == "resolved"
        assert entry["value"]

    def test_盤中ladder維持不含週線(self):
        ladder = _cfg()["scan_ladder"]
        for tf in ("5分", "60分"):
            assert "週" not in ladder[tf]["value"], \
                f"{tf} 原則上不掃週線，結案確認現行行為正確，不要加進去"

    def test_日線仍在盤中的掃描範圍內(self):
        """『盤中必掃60分與日線』——最忌諱五分短碰到日線壓力。"""
        for tf in ("5分", "60分"):
            assert "日" in _cfg()["scan_ladder"][tf]["value"]

    def test_兩個例外有記下來(self):
        exceptions = _cfg()["scan_intraday_to_weekly_pending"]["exceptions"]
        assert len(exceptions) == 2
        for e in exceptions:
            assert e["情境"] and e["既有對應"], "例外要寫明情境與 repo 的既有對應"

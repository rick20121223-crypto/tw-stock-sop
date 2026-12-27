"""
entry_rules（試單／加碼）pending 參數閘門的測試。

重點是「參數沒填齊就不產生訊號」這件事要擋得住，以及填齊之後閘門要真的
放行——後者用 monkeypatch 把 RULES 換成填好的版本來驗證，不是去改
sop_rules.yaml（老師還沒回答，正式設定檔必須維持 pending）。
"""
import copy

import pytest

import sop_decision as sd


def _fill(cfg: dict) -> dict:
    """把 cfg 底下所有 status=="pending" 的節點改成填好的樣子。"""
    if isinstance(cfg, dict):
        if cfg.get("status") == "pending":
            filled = {k: v for k, v in cfg.items() if k not in ("status", "todo")}
            filled["value"] = 0.15  # 任意非None值，這裡只驗證閘門、不驗證判讀
            return filled
        return {k: _fill(v) for k, v in cfg.items()}
    return cfg


class TestPendingGate:
    def test_只剩加碼還不會產生訊號(self):
        """2026-12-27：trial 參數齊、邏輯也實作了，所以它不再出現在「不會
        產生訊號」的清單裡；add_position 兩邊都還沒好，仍然要列。

        原本這條鎖的是「兩條都還不會產生訊號」，那個前提已經不成立——
        改的是測試不是程式。"""
        entry_cfg = sd.RULES["entry_rules"]
        assert sd.entry_rule_ready("trial") is True, "參數已齊"
        assert entry_cfg["trial"]["implemented"] is True, "偵測邏輯已實作"
        assert sd.entry_rule_ready("add_position") is False, "還缺參數"
        assert entry_cfg["add_position"]["implemented"] is False

        messages = sd.entry_rules_pending_messages()
        assert not any(m.startswith("試單｜") for m in messages), \
            f"試單已上線，不該還掛在待辦清單：{messages}"
        assert any(m.startswith("加碼｜") for m in messages)

    def test_缺的參數清單有列出來且不含已決定的值(self):
        trial_missing = sd.collect_pending_entry_params("trial")
        # （不列特定參數名——2026-12-10 一天內結案五題，每次都打掉這條）
        # 刻意不再斷言「某個特定參數仍在缺漏清單裡」——2026-12-10一天內就有
        # 三題結案，每次都害這條測試紅一次。改成結構性斷言：清單不能是空的、
        # 而且每一項都必須落在該規則宣告的依賴範圍內（trial 自己、sizing的
        # trial_pct、ma_naming、ma_projection_bars），這才是這條測試真正要
        # 鎖的東西。
        # 2026-12-13：trial 的參數已經全部結案，清單變成空的——所以不再斷言
        # 它非空（那正是「結案一題就紅一次」的同一類脆弱斷言）。改成：清單
        # 裡有東西的話，每一項都必須落在宣告的依賴範圍內。
        allowed_prefixes = ("trial.", "sizing.trial_pct", "ma_naming.", "ma_projection_bars")
        for m in trial_missing:
            assert m.startswith(allowed_prefixes), f"{m} 不在 trial 宣告的依賴範圍內"
        # 已經結案的題目不該再出現（老師回答或使用者決定過的）：
        for resolved in ("crash_definition", "stand_above_20ma", "short_term_account",
                          "min5_240_300_zone", "failure_exit", "trial_pct",
                          "swing_account", "daily_mtm_unused", "teacher_label_to_program"):
            assert not any(resolved in m for m in trial_missing), \
                f"{resolved} 已結案，不該還在缺漏清單裡"
        # 不再斷言 ma_projection_bars / teacher_label_to_program 仍在清單裡
        # ——它們同樣遲早會被結案打掉。「是否被納入依賴」已由上面的
        # allowed_prefixes 與下面的「互不污染」測試覆蓋。
        # sizing.trial_pct 2026-12-10定案（value=0.05、分母=帳戶淨值，**repo的
        # 決定**不是老師的數字），所以不再斷言它仍在缺漏清單裡——上面那個
        # resolved 迴圈已經在鎖「它不該再出現」。
        # allow_below_key_ma 是使用者已決定的值，不是pending，不該出現在缺的清單裡
        assert not any("allow_below_key_ma" in m for m in trial_missing)

        # add_position 這半邊同樣改成結構性斷言（原本綁 sizing.max_adds，
        # 2026-12-10 那題定案後又紅一次——同一類問題今天第三次）。
        add_missing = sd.collect_pending_entry_params("add_position")
        assert add_missing, "add_position 還沒全部填齊，清單不該是空的"
        add_allowed = ("add_position.", "sizing.add_pct", "sizing.max_adds",
                        "ma_naming.", "ma_projection_bars")
        for m in add_missing:
            assert m.startswith(add_allowed), f"{m} 不在 add_position 宣告的依賴範圍內"
        for decided in ("require_existing_trial_position", "add_pct", "max_adds"):
            assert not any(decided in m for m in add_missing), \
                f"{decided} 已決定，不該還在缺漏清單裡"

    def test_兩條規則的缺漏清單互不污染(self):
        trial_missing = sd.collect_pending_entry_params("trial")
        add_missing = sd.collect_pending_entry_params("add_position")
        assert not any(m.startswith("add_position.") for m in trial_missing)
        assert not any(m.startswith("trial.") for m in add_missing)

    def test_未知規則名稱直接報錯不要默默回傳空清單(self):
        with pytest.raises(ValueError):
            sd.collect_pending_entry_params("nonexistent")

    def test_顯示訊息含規則名稱與缺的參數(self):
        messages = sd.entry_rules_pending_messages()
        # 2026-12-27：trial 上線後清單只剩加碼一條。不寫死數量——寫死的話
        # 「又有一條規則上線」就會再紅一次（這條已經為此改過兩次）。
        assert messages, "加碼還沒好，清單不該是空的"
        # 訊息有兩種理由，依該規則當下的狀態決定要出現哪一種：
        #   還缺參數   → 「規則待確認：缺 ○○ 參數」，且必須提到真正還缺的某個
        #   參數齊了   → 「參數已向老師確認齊全，但規則的偵測邏輯尚未實作」
        for rule, prefix in (("add_position", "加碼｜"),):
            missing = sd.collect_pending_entry_params(rule)
            msg = next(m for m in messages if m.startswith(prefix))
            if missing:
                assert msg.startswith(f"{prefix}規則待確認：缺 "), msg
                names = [p.split(".")[-1] for p in missing]
                assert any(n in msg for n in names), \
                    f"{prefix}的訊息沒提到任何真正還缺的參數：{msg}"
            else:
                assert "尚未實作" in msg, \
                    f"{prefix}參數已齊，理由該講「沒實作」而不是「缺參數」：{msg}"

    def test_參數填齊後閘門放行(self, monkeypatch):
        rules = copy.deepcopy(sd.RULES)
        rules["entry_rules"] = _fill(rules["entry_rules"])
        monkeypatch.setattr(sd, "RULES", rules)
        assert sd.collect_pending_entry_params("trial") == []
        assert sd.entry_rule_ready("trial") is True
        assert sd.entry_rule_ready("add_position") is True
        assert sd.entry_rules_pending_report() == {}

    def test_規則本身關掉時不放行(self, monkeypatch):
        rules = copy.deepcopy(sd.RULES)
        rules["entry_rules"] = _fill(rules["entry_rules"])
        rules["entry_rules"]["trial"]["enabled"] = False
        monkeypatch.setattr(sd, "RULES", rules)
        assert sd.entry_rule_ready("trial") is False
        assert sd.entry_rule_ready("add_position") is True

    def test_pending_guard關掉時即使還有pending也放行(self, monkeypatch):
        """退路開關：參數填齊後想暫時跳過這層檢查用的，見yaml註解。"""
        rules = copy.deepcopy(sd.RULES)
        rules["entry_rules"]["pending_guard"]["enabled"] = False
        monkeypatch.setattr(sd, "RULES", rules)
        # 2026-12-13：改用 add_position——trial 的參數已經全部結案，拿它當
        # 「還有pending」的樣本已經不成立。
        assert sd.collect_pending_entry_params("add_position")  # 還是有缺
        assert sd.entry_rule_ready("add_position") is True      # 但閘門被關掉了


class TestYamlStillPending:
    """正式設定檔必須維持 pending——老師還沒回答，不可以有人順手填了預設值。"""

    def test_所有pending參數的value都是null(self):
        def walk(node, path=""):
            if isinstance(node, dict):
                if node.get("status") == "pending":
                    yield path, node
                for k, v in node.items():
                    yield from walk(v, f"{path}.{k}" if path else k)

        pending = list(walk(sd.RULES["entry_rules"], "entry_rules"))
        # 刻意不斷言固定筆數：這個區塊會隨著「老師回答一題就少一個、發現
        # 新問題就多一個」持續變動，寫死數字只會變成每次改設定檔都要跟著
        # 改的噪音。真正該守住的不變量是下面兩條（value 必須是 null、todo
        # 必須有內容），加上 test_export_pending_questions.py 那條「每個
        # pending 參數都要出現在導出的清單裡」。
        assert pending, "entry_rules 底下應該還有 pending 參數"
        for path, node in pending:
            assert node.get("value") is None, f"{path} 被填了預設值：{node.get('value')!r}"
            assert node.get("todo"), f"{path} 缺少 todo 說明"


# ==================================================================
# 2026-12-13：trial 的最後一個待填參數（timeframes.swing_account）由老師答掉
# 之後，trial 的 pending 清單會變成空的——但**試單規則的偵測邏輯從來沒有
# 實作過**（全 repo 沒有任何地方產生試單訊號，entry_rules_* 只被 home.py 與
# pages/3 拿來顯示提示）。如果只靠「有沒有 pending 參數」決定要不要示警，
# Dashboard 那行警告會直接消失，使用者會合理推論「試單規則上線了」。
# 所以加一個獨立的 implemented 旗標，把「老師沒答」跟「程式沒做」分開講。
# ==================================================================
class TestImplementedFlag:
    def test_試單已實作加碼仍未實作(self):
        """2026-12-27：trial 的偵測邏輯實作完成（_trial_entry_override），
        旗標跟著翻成 true；add_position 還沒寫，維持 false。

        原本這裡斷言「兩條都是 False」，那個前提已經不成立——改的是測試不是
        程式。這個旗標的用途是區分「老師沒答」與「程式沒做」，實作完就該翻，
        否則 Dashboard 會一直說試單沒上線。"""
        cfg = sd.RULES["entry_rules"]
        assert cfg["trial"]["implemented"] is True
        assert cfg["add_position"]["implemented"] is False, \
            "加碼的偵測邏輯還沒寫，不可以標成已實作"

    def test_試單實作後不再出現在待辦清單(self):
        """參數齊了、邏輯也寫了，就不該再出現在「還沒上線」的提示裡。"""
        assert sd.collect_pending_entry_params("trial") == [], \
            "前置：trial 的參數應該已經全部填齊"
        trial_msgs = [m for m in sd.entry_rules_pending_messages()
                      if m.startswith("試單")]
        assert trial_msgs == [], f"試單已實作，不該再示警：{trial_msgs}"

    def test_缺參數的規則理由仍然是缺參數(self):
        add_msgs = [m for m in sd.entry_rules_pending_messages()
                    if m.startswith("加碼")]
        assert add_msgs
        assert "缺" in add_msgs[0], f"加碼還缺參數，理由該講缺參數：{add_msgs[0]}"

    def test_entry_rule_ready仍然看參數不看實作(self):
        """entry_rule_ready 的語意是「參數齊不齊」，不要把 implemented 混進去
        ——兩件事分開才查得出是哪一邊卡住。"""
        assert sd.entry_rule_ready("trial") is True, "參數齊了就該是 True"
        assert sd.entry_rule_ready("add_position") is False, "還缺5項"


# ==================================================================
# 2026-12-19：pullback_ma_list 結案。老師給出「5/20/35/60MA」這份拉回清單
# 在各週期的對應，並解掉原本那個「拉回清單 vs 核心均線清單對不上」的矛盾
# ——兩份都用，角色不同：四條是**拉回測試線**，120/240/300 是搭配的
# **長天期區間／最終防線**。
# ==================================================================
class TestPullbackMaList:
    def _cfg(self):
        return sd.RULES["entry_rules"]["add_position"]["pullback_ma_list"]

    def test_已結案(self):
        assert self._cfg()["status"] == "resolved"
        assert self._cfg()["value"], "結案了就要有 value"

    def test_各週期的拉回清單(self):
        v = self._cfg()["value"]
        assert v["日"] == [5, 20, 35, 60], "日線是唯一四條全對應的週期"
        assert v["週"] == [5, 20, 35], "週線固定只看三條，沒有60MA"
        assert v["60分"] == [20, 60], "分線不設35MA；雖有5MA但拉回核心不看"
        assert v["5分"] == [20, 60], "5分不設35MA、拉回也不看5MA"

    def test_老師明確排除的不准混進來(self):
        v = self._cfg()["value"]
        assert 35 not in v["60分"] and 35 not in v["5分"], "分線固定不設35MA"
        assert 5 not in v["60分"] and 5 not in v["5分"], "分線拉回核心不看5MA"
        assert 60 not in v["週"], "週線固定只看5/20/35三條"
        assert 10 not in v["日"], "日線10MA可剔除"

    def test_搭配的長天期區間另外記不要混進拉回清單(self):
        zones = self._cfg()["support_zones"]
        assert zones["5分"] == [240, 300]
        assert zones["60分"] == [120, 240]
        assert zones["日"] == [120]
        assert zones["週"] == []

    def test_所有需要的均線repo都算得出來(self):
        """結案時確認過四個週期一條都不缺，不需要補算任何均線。"""
        from stock_core import TIMEFRAME_MA_PERIODS
        cfg = self._cfg()
        for tf in ("週", "日", "60分", "5分"):
            have = set(TIMEFRAME_MA_PERIODS[tf])
            for p in cfg["value"][tf] + cfg["support_zones"][tf]:
                assert p in have, f"{tf} 缺 MA{p}，規則套不上去"


# ==================================================================
# 2026-12-19：re_strengthen 結案。「再度轉強」不是單看一根紅K，而是三個
# 層面同時檢驗（均線結構／當日四關價／指標協同），而且幾乎全部可以用
# repo 既有的零件組合出來——跟 crash_definition 那次同一個結論：
# 「組合既有偵測，不要新寫一套」。
# ==================================================================
class TestReStrengthen:
    def _cfg(self):
        return sd.RULES["entry_rules"]["add_position"]["re_strengthen"]

    def test_已結案(self):
        assert self._cfg()["status"] == "resolved"
        assert self._cfg()["value"]

    def test_三個層面都記下來(self):
        layers = self._cfg()["layers"]
        assert set(layers) == {"ma_structure", "intraday_four_key", "indicators"}
        for name, layer in layers.items():
            assert layer["須確認"], f"{name} 要寫明這一層要確認什麼"
            assert layer["既有零件"], f"{name} 要指出可重用的既有零件"

    def test_均線三態那一層指向既有的前置函式(self):
        """老師講的「下彎→平緩→翻揚」正是 ma_turned_up_through_flat() 做的事，
        那支 2026-12-10 就寫好了、至今沒有呼叫端。"""
        parts = self._cfg()["layers"]["ma_structure"]["既有零件"]
        assert any("ma_turned_up_through_flat" in p for p in parts)
        from stock_core import ma_turned_up_through_flat  # noqa: F401  存在性檢查

    def test_今開那一層指向多方版今開轉折(self):
        parts = self._cfg()["layers"]["intraday_four_key"]["既有零件"]
        assert any("_detect_open_recovery" in p for p in parts)
        assert hasattr(sd, "_detect_open_recovery")

    def test_指標那一層記下與MTM用途三的交叉佐證(self):
        """層面3第一點是 MTM 用途③的**第二次獨立表態**，而且這次明確給出
        閘門（MACD零軸之上＋均線結構未壞）——正是當初那次回測沒有的條件。"""
        layer = self._cfg()["layers"]["indicators"]
        assert "mtm_low_golden_cross" in str(layer), "要指回那條被回測否決的規則"
        assert sd.RULES["indicators"]["mtm_low_golden_cross"]["enabled"] is False, \
            "重測有結果之前維持關閉"


# ==================================================================
# 2026-12-19：pullback_tolerance 結案。答案形狀跟 crash_definition 那次一樣
# ——**老師那邊沒有這個參數**。核心原則是把支撐／壓力看作「一個區間」而非
# 單一條線，只要進入目標均線或平台附近出現轉折反應就算，不一定要真的碰到。
# ==================================================================
class TestPullbackTolerance:
    def _cfg(self):
        return sd.RULES["entry_rules"]["add_position"]["pullback_tolerance"]

    def test_已結案且明確記為沒有固定門檻(self):
        cfg = self._cfg()
        assert cfg["status"] == "resolved"
        assert cfg["value"] == "no_fixed_threshold__zone_based"

    def test_三種有效型態都記下來(self):
        patterns = self._cfg()["valid_patterns"]
        assert len(patterns) == 3
        for p in patterns:
            assert p["型態"] and p["既有對應"]

    def test_判定三要件記下來(self):
        checks = self._cfg()["completion_checks"]
        assert len(checks) == 3, "防守均線斜率／當日四關價／指標同步轉強"

    def test_未解決的操作化缺口有明寫(self):
        """老師說沒有固定%，但「逼近但沒碰到」在程式裡還是需要一個數字。
        這個缺口不可以被當成已解決——不然就會有人默默填一個門檻進去，
        而且事後分不出那是老師給的還是我們補的。"""
        gap = self._cfg()["open_implementation_gap"]
        assert gap, "缺口必須明寫"
        assert "老師" in gap or "不是老師" in gap, "要標明那個數字不會是老師給的"

    def test_拉回清單是單線而搭配區間才是區間(self):
        """這正是缺口的來源：對 5分240~300、60分120~240 這種**區間**，
        區間本身就是容忍度、不用額外門檻；但對日35MA、週5MA 這種**單線**，
        「逼近但沒碰到」還是需要一個數字。"""
        pml = sd.RULES["entry_rules"]["add_position"]["pullback_ma_list"]
        assert pml["value"]["日"] == [5, 20, 35, 60]      # 單線
        assert pml["support_zones"]["5分"] == [240, 300]   # 區間

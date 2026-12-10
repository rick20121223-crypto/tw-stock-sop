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
    def test_目前兩條規則都還沒放行(self):
        assert sd.entry_rule_ready("trial") is False
        assert sd.entry_rule_ready("add_position") is False

    def test_缺的參數清單有列出來且不含已決定的值(self):
        trial_missing = sd.collect_pending_entry_params("trial")
        # （不列特定參數名——2026-12-10 一天內結案五題，每次都打掉這條）
        # 刻意不再斷言「某個特定參數仍在缺漏清單裡」——2026-12-10一天內就有
        # 三題結案，每次都害這條測試紅一次。改成結構性斷言：清單不能是空的、
        # 而且每一項都必須落在該規則宣告的依賴範圍內（trial 自己、sizing的
        # trial_pct、ma_naming、ma_projection_bars），這才是這條測試真正要
        # 鎖的東西。
        assert trial_missing, "trial 還沒全部填齊，清單不該是空的"
        allowed_prefixes = ("trial.", "sizing.trial_pct", "ma_naming.", "ma_projection_bars")
        for m in trial_missing:
            assert m.startswith(allowed_prefixes), f"{m} 不在 trial 宣告的依賴範圍內"
        # 已經結案的題目不該再出現（老師回答或使用者決定過的）：
        for resolved in ("crash_definition", "stand_above_20ma", "short_term_account",
                          "min5_240_300_zone", "failure_exit", "trial_pct"):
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
        assert len(messages) == 2
        assert any(m.startswith("試單｜規則待確認：缺 ") for m in messages)
        assert any(m.startswith("加碼｜規則待確認：缺 ") for m in messages)
        # 不綁特定參數名：每則訊息必須至少提到該規則**當下**真正還缺的某個
        # 參數（結案一題就要改一次斷言的寫法已經踩過三次）。
        for rule, prefix in (("trial", "試單｜"), ("add_position", "加碼｜")):
            missing = sd.collect_pending_entry_params(rule)
            msg = next(m for m in messages if m.startswith(prefix))
            names = [p.split(".")[-1] for p in missing]
            assert any(n in msg for n in names), \
                f"{prefix}的訊息沒提到任何真正還缺的參數：{msg}"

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
        assert sd.collect_pending_entry_params("trial")  # 還是有缺
        assert sd.entry_rule_ready("trial") is True      # 但閘門被關掉了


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

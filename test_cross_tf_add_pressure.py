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

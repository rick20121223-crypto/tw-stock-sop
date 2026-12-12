# 加碼否決跨週期重構 Phase 1（caveat-only）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 讓「加碼否決」能看到上層週期的下彎均線壓制——把偵測做成 per-timeframe 快照存進 `Verdict`，跨週期裁決搬到 `combine_timeframes` 那一層，本輪只掛 caveat 與記錄、不改任何結論。

**Architecture:** 方案 A。`evaluate_timeframe()` 內新增純偵測 `_detect_overhead_ma_pressure()`，把該週期「均線值>收盤且斜率下彎」的均線存進 `Verdict.overhead_ma_pressure`；`combine_timeframes()` 內新增 `_cross_tf_add_pressure()`，依 yaml `scan_ladder` 跨週期彙整。兩個公開函式的簽名都不動（全 repo 約 40 個呼叫檔零改動）。

**Tech Stack:** Python 3 / pandas / PyYAML / pytest 8.4.2（`venv/bin/pytest`）

**Spec:** `docs/superpowers/specs/2026-12-12-cross-tf-add-veto-design.md`

## Global Constraints

- **不可改變任何結論。** `Verdict.conclusion`、`Verdict.score`、combine 的 `最終建議` 字串都不准動。唯一允許變動的輸出是 caveat／但書與新增的結構化欄位。
- **`最終建議` 字串一個字都不改。** `classify_final()`（`sop_decision.py:2717`）是純字串比對，動了它就改變 `signal_log.csv` 的分類。
- **不可 mutate `Verdict.caveats`。** `combine_timeframes()` 裡 `detail[tf]["但書"]` 跟 `Verdict.caveats` 是**同一個 list 物件**（`sop_decision.py:2695` 附近 `"但書": v.caveats`）。要加字串必須**重新綁一個新 list**，不是 `append`。
- **`None` 與 `[]` 語意不同。** `overhead_ma_pressure is None` = 沒偵測（開關關／均線算不出來）；`== []` = 偵測過、確認沒壓制。缺資料**不可以**靜默當成沒壓制。
- **老師明確排除的均線不准加回去：** 60分**不設 35MA**、日線**不設 240MA**。
- **老師沒講的不准自己填。** `scan_ladder` 的「日」「週」兩個 entry 一律 `{value: null, status: pending}`。
- **既有兩個單週期否決機制完全不動：** `ma_step.key_down_penalty`、`watch_rules.bear_regime_fake_rally_guard`。
- **既有測試不准改。** 全套測試必須在零修改的情況下通過——這是「caveat-only」唯一站得住腳的證據。
- 測試慣例照 repo 現狀：pytest、中文測試名、`import sop_decision as sd`、用 `run_all_indicators()` 建合成 df、開關用 `RULES[...]` 直接改並 `try/finally` 還原（參考 `test_open_recovery_caveat.py:107-128`）。

## 明確不在本輪範圍（看到也不要順手做）

- **`veto_mode: "downgrade"` 的實際降級邏輯。** `first_gen_ma` 的 (c) 還
  pending，而且沒有任何回測證據支持這條規則會改善報酬。本輪只留開關位置。
- **`first_gen_ma` 條件①**（各週期的多空線是哪一條）。60分已定 20MA，
  日/週/5分老師沒講，不准推。
- **替 `pages/1_短線進場.py` 補抓日線。** 使用者明確決定本輪用誠實降級處理。
- **`add_position.require_existing_trial_position` 需要的持倉耦合**
  （判讀層查 `ledger_store.list_positions()`）。另一條獨立的結構問題。
- **既有兩個單週期否決機制**（`ma_step.key_down_penalty`、
  `watch_rules.bear_regime_fake_rally_guard`）**完全不動**。
- **不要「順手改善」鄰近程式碼／註解／格式**（CLAUDE.md §3 手術式改動）。

---

### Task 1: yaml 設定區塊 `overhead_ma_pressure`

**Files:**
- Modify: `sop_rules.yaml`（插在 `entry_rules.add_position` 的 `first_gen_ma` 區塊之後、第 1465 行那段「斜率明確向上」註解之前）
- Test: `test_cross_tf_add_pressure.py`（新建）

**Interfaces:**
- Consumes: 無
- Produces: `RULES["entry_rules"]["add_position"]["overhead_ma_pressure"]`，含鍵 `enabled: bool`、`veto_mode: str`、`require_above_close: bool`、`require_slope_down: bool`、`scan_ladder: dict`。`scan_ladder` 每個 entry 是 `{"value": dict|None, "status": "resolved"|"pending", ...}`，`value` 的形狀是 `{上層週期名: [均線期數, ...]}`。

- [ ] **Step 1: 寫失敗的測試**

新建 `test_cross_tf_add_pressure.py`：

```python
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
```

- [ ] **Step 2: 跑測試確認失敗**

Run: `venv/bin/pytest test_cross_tf_add_pressure.py -v`
Expected: FAIL，`KeyError: 'overhead_ma_pressure'`

- [ ] **Step 3: 寫 yaml 區塊**

在 `sop_rules.yaml` 第 1465 行那段「`# 「斜率明確向上」同樣不需要角度門檻`」註解**之前**插入（縮排對齊 `first_gen_ma`，即 4 格）：

```yaml
    # ----------------------------------------------------------------
    # 跨週期上方均線壓制掃描（first_gen_ma 條件②的實作）
    # ----------------------------------------------------------------
    # 2026-12-12新增。這是 first_gen_ma (a) ⭐⭐ 那條「跨週期、由小往大掃」
    # 的實作，也是那條 ⚠️⚠️ 結構性註記的解法：evaluate_timeframe() 一次只吃
    # 一個週期的df，看不到別的週期，所以偵測留在單週期（只記這個週期自己的
    # 均線壓制快照），跨週期裁決搬到 combine_timeframes 那一層。
    #
    # ⚠️ 本輪是 caveat-only：veto_mode: "caveat_only" 代表只掛但書與記錄，
    #    **完全不改變任何結論**。要升級成真正的否決（downgrade）必須先等
    #    first_gen_ma 的 (c) 答完，而且跑過回測——目前沒有任何回測證據支持
    #    這條規則會改善報酬，不要因為「老師說過」就直接打開。
    #
    # ⚠️ 這層的 enabled 是**獨立開關**，不受 pending_guard 影響。若改成由
    #    entry_rule_ready("add_position") 控制，因為 first_gen_ma 還 pending，
    #    偵測會永遠不執行。
    #
    # ⚠️ 2026-12-12 起 signal_log.csv 的「但書」欄位會多出這條規則產生的字串
    #    （結論不變）。之後比對歷史紀錄時，這個日期是斷點，不是資料異常。
    overhead_ma_pressure:
      enabled: true
      veto_mode: "caveat_only"   # caveat_only ／ downgrade（downgrade 尚未實作）
      require_above_close: true  # (b)：均線數值 > 收盤價
      require_slope_down: true   # (b)：且斜率下彎；兩者同時成立才算實質壓制
      # (b)① 判定一律用**收盤**，不是盤中最高價——盤中一度衝上去又收回來，
      # 只要收盤收不過去就算被壓制（老師案例：群聯現價2295、20MA在2450；
      # 緯穎收5035、上方壓著60分240MA的5050）。偵測程式直接比 latest["close"]。
      # (b)② 老師明講**沒有固定%門檻**，所以 gap_pct 只用來呈現「貼近天花板」
      # vs「均線還很遠」的差別，不拿來當判定門檻。
      scan_ladder:
        # key = 目前在看的「進場週期」；value = 要往上掃的週期與均線期數。
        # 均線清單取 (a) ⭐⭐ 那句跨週期的原話：「往上一層掃60分（60/120/
        # 240MA）與日線（20/35/60/120MA）」。
        # ⚠️ 兩個刻意不自己調和的差異，照抄老師原話：
        #   ①(a) 的通用清單寫「60分 掃 20／60／120／240MA」，比 ⭐⭐ 這句多
        #     一條 20MA。本實作取 ⭐⭐ 的版本，因為這條規則本身就是跨週期
        #     掃描。差異待逐條對原文時釐清。
        #   ②60分 的 ladder 裡含 60分自己。對 60分進場而言那是**同週期**掃描
        #     不是跨週期，但老師那句把 60分 與日線並列為兩個掃描目標，所以
        #     照列，不自己砍掉。
        # ⚠️ 老師明確排除的不要加回去：60分**不設35MA**、日線**不設240MA**。
        "5分":
          value: {"60分": [60, 120, 240], "日": [20, 35, 60, 120]}
          status: resolved
        "60分":
          value: {"60分": [60, 120, 240], "日": [20, 35, 60, 120]}
          status: resolved
        "日":
          value: null
          status: pending
          todo: "問老師：看日線進場時要往上掃哪個週期／哪些均線？週線MA20/35？(a) 只講了「看5分或60分準備進場」的情形，沒講日線往上掃什麼。"
        "週":
          value: null
          status: pending
          todo: "問老師：週線是不是最上層（沒有更上層可掃）？還是週線本身也要被下層當成掃描目標？(a) 完全沒提到週線。"
```

- [ ] **Step 4: 跑測試確認通過**

Run: `venv/bin/pytest test_cross_tf_add_pressure.py -v`
Expected: 5 passed

- [ ] **Step 5: 確認既有測試沒被影響**

Run: `venv/bin/pytest test_entry_rules_pending.py test_sop_rule_conflicts.py -v`
Expected: all passed。

已查證過不會紅：`test_entry_rules_pending.py:61` 的 `add_allowed` 含
`"add_position."` 前綴，而新增的 pending 路徑是
`add_position.overhead_ma_pressure.scan_ladder.日`／`...週`，符合前綴斷言；
該檔用的是結構性斷言，不是對缺參數清單做精確比對。`test_pending_messages`
斷言的 `len(messages) == 2` 也不受影響（規則數量沒變，還是 trial + add_position）。

若真的紅了，**不要改既有測試**——停下來回報。

- [ ] **Step 6: Commit**

```bash
git add sop_rules.yaml test_cross_tf_add_pressure.py
git commit -m "新增跨週期上方均線壓制設定區塊（caveat-only，老師沒講的留pending)

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```

---

### Task 2: 偵測層 `_detect_overhead_ma_pressure()` + `Verdict` 欄位

**Files:**
- Modify: `sop_decision.py:27-34`（`from stock_core import ...` 加 `TIMEFRAME_MA_PERIODS`）
- Modify: `sop_decision.py:136-146`（`Verdict` dataclass 加欄位）
- Modify: `sop_decision.py`（新函式插在 `_detect_ma_add_conflict()` 之後，即第 1813 行附近）
- Modify: `sop_decision.py:2507-2521`（`evaluate_timeframe` 的 return 區塊）
- Test: `test_cross_tf_add_pressure.py`

**Interfaces:**
- Consumes: Task 1 的 `RULES["entry_rules"]["add_position"]["overhead_ma_pressure"]`
- Produces:
  - `_detect_overhead_ma_pressure(df: pd.DataFrame, tf: str, latest: pd.Series, cfg: dict) -> Optional[List[dict]]`，每筆 dict 的鍵是 `timeframe`／`ma_col`／`ma_value`／`close`／`gap_pct`／`slope`
  - `Verdict.overhead_ma_pressure: Optional[List[dict]] = None`

- [ ] **Step 1: 寫失敗的測試**

append 到 `test_cross_tf_add_pressure.py`：

```python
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
        cfg["enabled"] = True
        on = sd.evaluate_timeframe(df, "60分")
        cfg["enabled"] = False
        off = sd.evaluate_timeframe(df, "60分")
        cfg["enabled"] = True
        assert on.conclusion == off.conclusion
        assert on.score == off.score
        assert on.caveats == off.caveats, "偵測層本身不掛caveat，但書是combine層才加"
```

- [ ] **Step 2: 跑測試確認失敗**

Run: `venv/bin/pytest test_cross_tf_add_pressure.py::TestDetect -v`
Expected: FAIL，`AttributeError: module 'sop_decision' has no attribute '_detect_overhead_ma_pressure'`

- [ ] **Step 3a: 加 import**

`sop_decision.py:27-34` 的 `from stock_core import (...)` 加一行（維持字母順序，`TIMEFRAME_MA_PERIODS` 放在 `ma_slope` 之後、`normalize_timeframe` 之前不符字母序，依現有大寫在前的排法放在 `KEY_MA` 之後）：

```python
from stock_core import (
    FAST_MA,
    HALF_YEAR_MA,
    KEY_MA,
    TIMEFRAME_MA_PERIODS,
    ma_slope,
    normalize_timeframe,
)
```

- [ ] **Step 3b: 加 `Verdict` 欄位**

`sop_decision.py:146` 的 `ma_add_conflict` 那行之後加：

```python
    # 「均線值>收盤且斜率下彎」的上方壓制均線快照（見_detect_overhead_ma_pressure）。
    # None=沒偵測（開關關／均線算不出來），[]=偵測過確認沒壓制——這個區分是
    # combine 層「誠實降級」的基礎，不可以把兩者混成一個空list。
    overhead_ma_pressure: Optional[List[dict]] = None
```

- [ ] **Step 3c: 寫偵測函式**

插在 `_detect_ma_add_conflict()` 之後（第 1813 行附近，即 `_legs_untested_check` 的區塊註解之前）：

```python
# ------------------------------------------------------------------
# 上方均線壓制快照（純偵測，不改結論）
# ------------------------------------------------------------------
# 2026-12-12新增，實作 sop_rules.yaml entry_rules.add_position.first_gen_ma
# 的條件②（(b)：均線數值>收盤 **且** 斜率下彎，兩者同時成立才算實質壓制；
# 判定用收盤，不是盤中最高價）。
#
# 這層刻意只掃「這個週期自己的均線」、**不套 scan_ladder**：偵測保持笨而可
# 重用，「哪個週期該看上層哪幾條」的規則住在 ladder 裡，由 combine 層過濾
# （見_cross_tf_add_pressure）。evaluate_timeframe() 一次只吃一個週期的df，
# 不可能在這裡做跨週期判斷——那正是 first_gen_ma (a) 那條 ⚠️⚠️ 註記講的
# 結構問題。
#
# 回傳值要區分 None 與 []：
#   None = 沒偵測（開關關閉／這個週期一條均線都算不出來）
#   []   = 偵測過，確認沒有壓制
# 這個區分是「誠實降級」的基礎——缺資料不可以靜默當成沒壓制。
# ------------------------------------------------------------------
def _detect_overhead_ma_pressure(df: pd.DataFrame, tf: str, latest: pd.Series,
                                  cfg: dict) -> Optional[List[dict]]:
    if not cfg.get("enabled", False):
        return None
    close = latest.get("close")
    if pd.isna(close):
        return None

    slope_lookback = RULES["indicators"]["ma_slope"]["lookback"]
    require_above = cfg.get("require_above_close", True)
    require_down = cfg.get("require_slope_down", True)

    hits: List[dict] = []
    scanned = 0
    for period in TIMEFRAME_MA_PERIODS[tf]:
        ma_col = f"MA{period}"
        if ma_col not in df.columns:
            continue
        ma_value = latest.get(ma_col)
        if pd.isna(ma_value):
            continue
        scanned += 1
        slope = ma_slope(df, ma_col, lookback=slope_lookback)
        if require_above and not float(ma_value) > float(close):
            continue
        if require_down and slope != "下彎":
            continue
        hits.append({
            "timeframe": tf,
            "ma_col": ma_col,
            "ma_value": round(float(ma_value), 2),
            "close": round(float(close), 2),
            # 正值＝均線壓在收盤上方幾%。老師明講沒有固定%門檻，這個數字
            # 只用來呈現「貼近天花板」vs「均線還很遠」，不當判定門檻。
            "gap_pct": round((float(ma_value) - float(close)) / float(close) * 100, 2),
            "slope": slope,
        })

    if scanned == 0:
        return None     # 一條均線都算不出來 → 沒偵測，不是「沒壓制」
    return hits
```

- [ ] **Step 3d: 接到 `evaluate_timeframe` 的 return**

`sop_decision.py:2513` 的 `ma_add_conflict = _detect_ma_add_conflict(...)` 之後加：

```python
    # ---- 2026-12-12新增：上方均線壓制快照。純記錄，跨週期裁決在
    # combine_timeframes 層（見_detect_overhead_ma_pressure 區塊註解）。----
    overhead_ma_pressure = _detect_overhead_ma_pressure(
        df, tf, latest,
        RULES.get("entry_rules", {}).get("add_position", {}).get(
            "overhead_ma_pressure", {}))
```

並把 return 改成：

```python
    return Verdict(conclusion=conclusion, confidence=confidence, score=score,
                    reasons=reasons, caveats=caveats,
                    volume_breakout_confirmed=triangle_breakout_confirmed,
                    suggested_exposure=suggested_exposure,
                    ma_add_conflict=ma_add_conflict,
                    overhead_ma_pressure=overhead_ma_pressure)
```

- [ ] **Step 4: 跑測試確認通過**

Run: `venv/bin/pytest test_cross_tf_add_pressure.py -v`
Expected: 13 passed

- [ ] **Step 5: 跑全套既有測試，確認零影響**

Run: `venv/bin/pytest -x -q 2>&1 | tail -20`
Expected: 全部通過，**且沒有改動任何既有測試檔**。若有既有測試失敗，停下回報——那代表偵測層意外動到了結論，違反 Global Constraints。

- [ ] **Step 6: Commit**

```bash
git add sop_decision.py test_cross_tf_add_pressure.py
git commit -m "新增上方均線壓制偵測（單週期快照，純偵測不改結論）

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```

---

### Task 3: combine 層 `_cross_tf_add_pressure()` + 但書輸出

**Files:**
- Modify: `sop_decision.py`（新函式插在 `combine_timeframes()` 之前，即第 2691 行附近）
- Modify: `sop_decision.py:2705-2709`（`combine_timeframes()` 的 mode 分派區塊）
- Test: `test_cross_tf_add_pressure.py`

**Interfaces:**
- Consumes: Task 2 的 `Verdict.overhead_ma_pressure`、Task 1 的 `scan_ladder`
- Produces: `_cross_tf_add_pressure(verdicts: Dict[str, Verdict], cfg: dict) -> dict`，回傳
  `{"依進場週期": {entry_tf: {"pressure": [dict], "unverified_tfs": [str], "但書": [str]}}, "規則未定週期": [str]}`，沒東西可報時回 `{}`。
  `combine_timeframes()` 的結果在有內容時多一個 top-level key `"跨週期加碼壓制"`。

- [ ] **Step 1: 寫失敗的測試**

append 到 `test_cross_tf_add_pressure.py`：

```python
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
        cfg["enabled"] = True
        on = sd.combine_timeframes(verdicts)["最終建議"]
        cfg["enabled"] = False
        off = sd.combine_timeframes(verdicts)["最終建議"]
        cfg["enabled"] = True
        assert on == off, f"最終建議被改變了：{on!r} vs {off!r}"
        assert sd.classify_final(on) == sd.classify_final(off)
```

- [ ] **Step 2: 跑測試確認失敗**

Run: `venv/bin/pytest test_cross_tf_add_pressure.py::TestCrossTf -v`
Expected: FAIL，`AttributeError: ... has no attribute '_cross_tf_add_pressure'`

- [ ] **Step 3a: 寫彙整函式**

插在 `def combine_timeframes(` 之前（第 2691 行附近）：

```python
# ------------------------------------------------------------------
# 跨週期上方均線壓制彙整（caveat-only）
# ------------------------------------------------------------------
# 2026-12-12新增。這裡就是 sop_rules.yaml first_gen_ma (a) 那條 ⚠️⚠️ 註記
# 指定的落點：「加碼否決就不能住在 evaluate_timeframe 裡，得往上搬到
# combine_timeframes」——只有這一層同時拿到各週期的結果。
#
# 老師 (a) ⭐⭐：現在在看5分或60分準備進場／搶反彈時，不能只掃當下週期，
# 還要往上掃 60分 與日線有沒有下彎均線壓在頭上。scan_ladder 就是「哪個進場
# 週期要往上掃哪些週期的哪幾條均線」。
#
# 三種結果刻意分開記，不混成一個 bool：
#   pressure        ：命中的壓制均線
#   unverified_tfs  ：ladder 要掃、但這次判讀沒有那個週期的資料（或快照是
#                     None）→ **誠實降級**，明寫無法驗證。絕對不可以靜默
#                     當成沒壓制——靜默放行才是危險的那個方向。
#                     實際案例：pages/1_短線進場.py 只抓60分/5分，沒有日線。
#   pending_tfs     ：ladder 還是 pending（老師沒講日線/週線往上掃什麼）→
#                     規則未定，不是資料問題，不生成使用者可見但書。
#
# ⚠️ 本輪 veto_mode 固定 "caveat_only"：只回傳記錄與但書字串，不改任何結論、
#    不動「最終建議」。
# ------------------------------------------------------------------
def _cross_tf_add_pressure(verdicts: Dict[str, Verdict], cfg: dict) -> dict:
    if not cfg.get("enabled", False):
        return {}
    ladder_cfg = cfg.get("scan_ladder") or {}

    by_entry_tf: Dict[str, dict] = {}
    pending_entry_tfs: List[str] = []

    for entry_tf in verdicts:
        entry = ladder_cfg.get(entry_tf)
        if not isinstance(entry, dict):
            continue                      # 這個週期沒有 ladder 設定，略過
        ladder = entry.get("value")
        if entry.get("status") == "pending" or not ladder:
            pending_entry_tfs.append(entry_tf)
            continue

        pressure: List[dict] = []
        unverified: List[str] = []
        for upper_tf, periods in ladder.items():
            upper = verdicts.get(upper_tf)
            snapshot = upper.overhead_ma_pressure if upper is not None else None
            if snapshot is None:
                unverified.append(upper_tf)
                continue
            wanted = {f"MA{p}" for p in periods}
            pressure.extend(h for h in snapshot if h["ma_col"] in wanted)

        caveats = _cross_tf_add_pressure_caveats(pressure, unverified)
        if pressure or unverified:
            by_entry_tf[entry_tf] = {
                "pressure": pressure,
                "unverified_tfs": unverified,
                "但書": caveats,
            }

    if not by_entry_tf and not pending_entry_tfs:
        return {}
    return {"依進場週期": by_entry_tf, "規則未定週期": pending_entry_tfs}


def _cross_tf_add_pressure_caveats(pressure: List[dict],
                                    unverified: List[str]) -> List[str]:
    """把壓制結果轉成白話但書。PRODUCT.md 原則5：給不熟技術指標的家人/朋友
    看的結論要有白話說明，不能只丟均線數字。"""
    out = []
    if pressure:
        detail = "、".join(
            f"{h['timeframe']}{h['ma_col']}在收盤上方{h['gap_pct']}%"
            for h in pressure
        )
        out.append(
            f"⚠️ 上方還有{len(pressure)}條下彎均線壓著（{detail}），"
            "小均線打不贏大均線，依但丁老師規則不加碼"
            "（僅提示，本輪不改變結論）"
        )
    if unverified:
        out.append(
            f"本次判讀沒有{'、'.join(unverified)}週期的資料，無法驗證上層是否有"
            "下彎均線壓制——這不等於沒有壓制，加碼前請自行確認上層週期"
        )
    return out
```

- [ ] **Step 3b: 接到 `combine_timeframes`**

把 `sop_decision.py:2705-2709` 那段改成：

```python
    mode_cfg = RULES["watch_rules"].get("combine_timeframes_mode", {})
    if mode_cfg.get("mode") == "day_60m_primary":
        result = _combine_timeframes_day_60m_primary(verdicts, detail, mode_cfg)
    else:
        result = _combine_timeframes_legacy(verdicts, detail)

    # ---- 2026-12-12新增：跨週期上方均線壓制（caveat-only）。兩個 combine
    # 模式共用同一個掛點，不在各自的 _combine_timeframes_* 內部各寫一份。
    # 刻意只動 result 的新欄位與 detail 的但書，「最終建議」一個字都不改
    # ——classify_final() 是純字串比對，動它就會改變 signal_log.csv 的分類。
    pressure = _cross_tf_add_pressure(
        verdicts,
        RULES.get("entry_rules", {}).get("add_position", {}).get(
            "overhead_ma_pressure", {}))
    if pressure:
        result["跨週期加碼壓制"] = pressure
        for entry_tf, info in pressure.get("依進場週期", {}).items():
            if info["但書"] and entry_tf in detail:
                # ⚠️ 重新綁一個新 list，**不是 append**：detail[tf]["但書"] 跟
                # Verdict.caveats 是同一個 list 物件（上面 detail 是用
                # v.caveats 直接建的），append 會回頭改到上游的 Verdict，
                # 呼叫端就會看到跟自己算出來的不一致。
                detail[entry_tf]["但書"] = list(detail[entry_tf]["但書"]) + info["但書"]
    return result
```

- [ ] **Step 4: 跑測試確認通過**

Run: `venv/bin/pytest test_cross_tf_add_pressure.py -v`
Expected: 24 passed

- [ ] **Step 5: 跑全套既有測試，確認零影響**

Run: `venv/bin/pytest -q 2>&1 | tail -20`
Expected: 全部通過，且**沒有改動任何既有測試檔**。用 `git status` 確認只有 `sop_decision.py`／`sop_rules.yaml`／`test_cross_tf_add_pressure.py` 被改。

- [ ] **Step 6: Commit**

```bash
git add sop_decision.py test_cross_tf_add_pressure.py
git commit -m "跨週期加碼壓制彙整搬到combine層（yaml那條⚠️⚠️的落點）

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```

---

### Task 4: 真實資料驗證 + 結案紀錄

**Files:**
- Modify: `sop_rules.yaml`（`first_gen_ma` 的 (a) ⚠️⚠️ 註記：補上「已實作」指路）
- Regenerate: `docs/ask-dante-pending-params.md`
  ⚠️ **這個檔是自動生成的，不可以手改**——`export_pending_questions.py:26,167`
  用 `OUT_PATH.write_text()` 整份覆寫。要更新就重跑那支腳本。
- Create: 無新檔

**Interfaces:**
- Consumes: Task 1-3 的全部成果
- Produces: 無程式介面；產出是驗證紀錄與交叉引用

- [ ] **Step 1: 拿真實股票跑一次，目視輸出**

Run（需要 FinMind token 與 Fugle key，從 `.streamlit/secrets.toml` 取；若兩者都沒有就跳到 Step 2 並回報跳過原因）：

```bash
venv/bin/python multi_timeframe_check.py 2330 TW "$FINMIND_TOKEN" "$FUGLE_KEY"
```

檢查三件事並把輸出貼進回報：
1. `最終建議` 跟改動前一致（可先 `git stash` 跑一次對照）
2. 60分/5分 的但書有出現壓制或「無法驗證」字串，而且文字讀得通
3. 沒有 traceback

- [ ] **Step 2: 確認短線進場頁的誠實降級真的會觸發**

Run:

```bash
venv/bin/python -c "
import sop_decision as sd
v = {'60分': sd.Verdict('觀望','中',0.0,[],[],overhead_ma_pressure=[]),
     '5分':  sd.Verdict('觀望','中',0.0,[],[],overhead_ma_pressure=[])}
r = sd.combine_timeframes(v)
print('最終建議:', r['最終建議'])
print('壓制欄位:', r.get('跨週期加碼壓制'))
print('60分但書:', r['各週期明細']['60分']['但書'])
"
```

Expected: `unverified_tfs` 含 `日`，但書出現「無法驗證」；`最終建議` 仍是「觀望」。這重現的是 `pages/1_短線進場.py` 只抓 60分/5分 的實際情境。

- [ ] **Step 3: 在 yaml 的 ⚠️⚠️ 註記補上指路**

`sop_rules.yaml` 的 `first_gen_ma` (a) 那段 ⚠️⚠️ 註記（約第 1399-1407 行）結尾加：

```yaml
      #     2026-12-12：這個結構重構已完成 Phase 1（caveat-only）——偵測在
      #     _detect_overhead_ma_pressure()（單週期快照）、跨週期彙整在
      #     _cross_tf_add_pressure()（combine 層，就是上面講的落點）。設定見
      #     本區塊下方的 overhead_ma_pressure。**目前只掛但書不改結論**，
      #     升級成真正的否決還要等 (c) 答完＋回測。
```

- [ ] **Step 4: 重新生成待問老師清單**

Run:

```bash
venv/bin/python export_pending_questions.py
```

Expected: `docs/ask-dante-pending-params.md` 的「合計還缺 N 項」從 **7 項變成
9 項**（新增 `scan_ladder` 的「日」「週」兩個 pending），且兩個 `todo` 文字
出現在清單裡。這個增加是**正確的**——老師確實還沒講那兩個週期往上掃什麼。
用 `git diff docs/ask-dante-pending-params.md` 確認只有這兩項與計數變動；
若連「平台優先 vs 均線裁決權」那段的案例表也變了，那是 conflicts CSV 的
日常累積，不是本次改動造成的。

- [ ] **Step 5: 最後一次全套測試**

Run: `venv/bin/pytest -q 2>&1 | tail -5`
Expected: 全部通過

- [ ] **Step 6: Commit**

```bash
git add sop_rules.yaml docs/ask-dante-pending-params.md
git commit -m "yaml交叉引用：跨週期加碼否決Phase 1已實作（caveat-only）

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```

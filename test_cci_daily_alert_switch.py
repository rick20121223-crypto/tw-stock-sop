"""CCI 示警的適用週期：日線要不要納入（對照開關，預設維持現狀）。

來源：2026-12-26 聯合課程（但丁老師）現場校準指標參數時明講——
「CCI 參數全部統一設定為 12，**且日線週期較準，60 分線較看不出來**」。

而本程式目前是 indicators.cci.applicable_timeframes = ["60分", "5分"]：
**只在老師說看不出來的週期上用，他說準的日線反而沒用**。

⚠️ 這跟 2026-12-10 已經記在案的那個落差是**兩件不同的事**，不要混為一談：
  那一條是「門檻」——老師說看勾頭轉折就好、不必等交叉 ±100，而程式用的是
  ±100 折返（indicators.cci 區塊上方的註解）。
  這一條是「週期」——用在哪幾個週期上。
兩條都還沒回測，各自獨立。

為什麼要開關而不是直接改那份清單：把「日」加進去會讓 cci_exit_alert 在日線
觸發，經 watch_rules.cci_exit_alert_downgrade **直接把結論降級成觀望**——
那是會改變每日判讀結果的事，照這個 repo 的慣例（gap_levels.resistance_
participates_in_scoring／mtm.cross_mode／kd365_divergence_triggers_50）
必須先有對照開關與回測，不是看到課程講了就改預設值。

這支測試只驗「開關真的有效、而且關著的時候零行為變更」。日線示警到底有沒有
鑑別力是 test_cci_daily_alert_backtest.py 的事（需要 FinMind 額度）。

用法（在專案資料夾內執行，不需要API）：
    python3 -m pytest test_cci_daily_alert_switch.py -q
"""
import pandas as pd
import pytest

import sop_decision as sd


@pytest.fixture
def cci_cfg():
    return sd.RULES["indicators"]["cci"]


def _bear_foldback_df(cfg):
    """做一段「曾站上+100、最近 confirm_bars 根都已折返到門檻之下」的 CCI。

    視窗對齊見 _step5b_cci：touch_window 取 confirm 視窗正前方的
    lookback_bars 根，兩個視窗刻意不重疊（2026-10-31 修掉的那個 bug）。
    """
    confirm = cfg.get("confirm_bars", 1)
    lookback = cfg["lookback_bars"]
    threshold = cfg["signal_threshold"]
    touched = [threshold + 20.0] * lookback          # 曾站上 +100
    folded = [threshold - 50.0] * confirm            # 最近 N 根都已折返
    series = [0.0] * 5 + touched + folded
    return pd.DataFrame({"CCI": series})


def _run(tf, cfg, monkeypatch, daily_enabled=None):
    if daily_enabled is not None:
        monkeypatch.setitem(cfg, "daily_alert_enabled", daily_enabled)
    df = _bear_foldback_df(cfg)
    reasons, caveats = [], []
    alert, bias = sd._step5b_cci(df, tf, df.iloc[-1], reasons, caveats)
    return alert, bias, reasons, caveats


def test_default_keeps_daily_silent(cci_cfg, monkeypatch):
    """預設（開關關著）：同一段會讓 60 分示警的 CCI，在日線完全不出聲。
    這就是 2026-12-26 之前的行為，不能因為加了開關就變了。"""
    assert cci_cfg.get("daily_alert_enabled") is False, "預設必須是關著的"

    alert_60, bias_60, reasons_60, _ = _run("60分", cci_cfg, monkeypatch)
    alert_day, bias_day, reasons_day, _ = _run("日", cci_cfg, monkeypatch)

    assert alert_60 is True and bias_60 == -1.0
    assert any("CCI由" in r for r in reasons_60)
    assert alert_day is False and bias_day == 0.0
    assert reasons_day == []


def test_switch_on_makes_daily_fire(cci_cfg, monkeypatch):
    """開關打開：日線用跟 60 分完全一樣的判法（同樣的門檻、同樣的確認根數），
    不是另外一套邏輯——課程改的是「用在哪個週期」，不是「怎麼判」。"""
    alert_day, bias_day, reasons_day, _ = _run("日", cci_cfg, monkeypatch, daily_enabled=True)
    alert_60, bias_60, reasons_60, _ = _run("60分", cci_cfg, monkeypatch, daily_enabled=True)

    assert alert_day is True and bias_day == -1.0
    assert reasons_day == reasons_60


def test_switch_does_not_touch_the_other_timeframes(cci_cfg, monkeypatch):
    """開關只管日線。週線兩種狀態下都不該出聲（老師沒說週線，
    不要順手把它一起放進去）。"""
    for enabled in (False, True):
        alert, bias, reasons, _ = _run("週", cci_cfg, monkeypatch, daily_enabled=enabled)
        assert alert is False and bias == 0.0 and reasons == []


def test_weighted_scoring_follows_the_same_switch(cci_cfg, monkeypatch):
    """scoring.mode="weighted_48_20_20" 的指標組也要跟著同一個開關走，
    不能一邊認得日線 CCI、另一邊不認得——兩邊分岔的話，加權模式會把一個
    永遠是 0 的 cci_bias 算進 1/3 權重。"""
    cfg = sd.RULES["indicators"]["scoring"]["weighted_48_20_20"]

    monkeypatch.setitem(cci_cfg, "daily_alert_enabled", False)
    off = sd._weighted_score_48_20_20(0.0, 0.0, 0.0, 0.0, -1.0, "日", cfg)

    monkeypatch.setitem(cci_cfg, "daily_alert_enabled", True)
    on = sd._weighted_score_48_20_20(0.0, 0.0, 0.0, 0.0, -1.0, "日", cfg)

    assert off != on, "開關打開後，日線的加權計分要把 cci_bias 算進去"

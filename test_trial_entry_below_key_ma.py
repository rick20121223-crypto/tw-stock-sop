"""試單規則：生死線還在下壓、股價也還在它下面時，也能出買訊。

為什麼要有這條：2026-12-26 聯合課程（但丁老師）嘉澤（3533）案例——60分線打出
W 底、1,495~1,570 平台假跌破後站回，老師明確說「帳戶完全空手、沒有其他部位吃掉
資金的話，先用 2~3 成資金試單是可以的」。而本程式在那個位置**只會輸出賣出減碼**：
60分的生死線是 MA240，下彎且股價在其下 → key_ma_down_veto → hard_sell，沒有
任何例外路徑。

使用者 2026-12-06 就已經授權過這個例外（entry_rules.trial.allow_below_key_ma:
true），但 2026-12-27 查證發現：**全 repo 沒有任何程式讀那個設定**，而且
sop_rules.yaml 自己記著 `trial.implemented: false`（「參數填齊了但偵測邏輯從來
沒寫」）。所以買訊出不來不是門檻調太嚴，是那條路沒鋪。

⚠️ 這個例外只解開 hard_sell 的**生死線那一半**。四關價破底、MACD死叉確認、
頂背離+OBV、KD365 Double Check 這些其他否決仍然有效——老師講的是「均線還在
下壓時可以試單」，不是「什麼都不看就買」。

用法（在專案資料夾內執行，不需要API）：
    python3 -m pytest test_trial_entry_below_key_ma.py -q
"""
import numpy as np
import pandas as pd
import pytest

import sop_decision as sd
from stock_core import run_all_indicators


@pytest.fixture
def trial_cfg():
    return sd.RULES["entry_rules"]["trial"]


def _ok(**over):
    """所有條件都成立的那組輸入，測試再逐項推翻。"""
    base = dict(tf="60分", key_ma_down_veto=True, other_hard_sell=False,
                has_left_side_support=True, held_above_open=True,
                indicator_turn=True, extreme_deviation=False)
    base.update(over)
    return base


# ------------------------------------------------------------------
# 純函式：什麼情況下可以推翻生死線否決
# ------------------------------------------------------------------
def test_all_conditions_met_allows_the_override():
    assert sd._trial_entry_override(**_ok()) is True


def test_other_hard_sell_reasons_still_veto():
    """只解開生死線那一半。四關價破底／死叉確認等仍然否決——老師說的是
    「均線下壓也可以試單」，不是「什麼都不看就買」。"""
    assert sd._trial_entry_override(**_ok(other_hard_sell=True)) is False


def test_requires_left_side_support():
    """沒有左側結構（平台假跌破站回／兩隻腳未破／W底）就只是接下跌刀。"""
    assert sd._trial_entry_override(**_ok(has_left_side_support=False)) is False


def test_requires_holding_above_the_day_open():
    """課程的出場條件之一就是「當日開盤價沒站穩就該先出」，
    那麼進場當然也要站穩。"""
    assert sd._trial_entry_override(**_ok(held_above_open=False)) is False


def test_requires_an_indicator_turn():
    """嘉澤那張圖上 MTM 雙線金叉、KD 金叉、MACD 零軸下金叉三個同時成立。
    一個都沒有的話只是價格站回平台，沒有動能表態。"""
    assert sd._trial_entry_override(**_ok(indicator_turn=False)) is False


def test_extreme_deviation_still_blocks():
    """乖離鐵律不開例外——2026-12-09 已向老師確認過「離均線很遠不等於
    可以摸底」，試單不為它開洞。"""
    assert sd._trial_entry_override(**_ok(extreme_deviation=True)) is False


def test_does_nothing_when_there_is_no_veto_to_override():
    """沒有生死線否決時這條規則不該插手（股價已站上生死線，走原本的路）。"""
    assert sd._trial_entry_override(**_ok(key_ma_down_veto=False)) is False


def test_switch_off_restores_the_old_behaviour(trial_cfg, monkeypatch):
    """allow_below_key_ma 設回 false 就完全退回 2026-12-27 之前的行為。"""
    monkeypatch.setitem(trial_cfg, "allow_below_key_ma", False)
    assert sd._trial_entry_override(**_ok()) is False


def test_enabled_flag_also_switches_it_off(trial_cfg, monkeypatch):
    monkeypatch.setitem(trial_cfg, "enabled", False)
    assert sd._trial_entry_override(**_ok()) is False


def test_implemented_flag_is_now_true(trial_cfg):
    """sop_rules.yaml 用這個旗標區分「老師沒答」與「程式沒做」。
    邏輯寫完了就要翻過來，否則 Dashboard 會一直說試單沒上線。"""
    assert trial_cfg["implemented"] is True


# ------------------------------------------------------------------
# 平台版的假跌破站回（原本只有日線 MA35 版）
# ------------------------------------------------------------------
def _frame():
    """長空頭讓 60分 MA240 下彎並壓在上方，最後打出平台、假跌破後迅速站回
    ——嘉澤 1,495~1,570 那個型態的合成版。"""
    n = 400
    down = np.linspace(200, 100, 300)
    # 底部刻意用**平坦**打底，不要用 sin 波：波動的底部會讓 MACD/OBV 判出
    # 頂背離，觸發 volume_bear_confirm 這個**另一個** hard_sell，端到端就測不到
    # 生死線那一半（而且那個否決是對的，不該為它開洞）。踩過一次，記下來。
    base = np.full(100, 100.0)
    close = np.concatenate([down, base])
    close[-6:-3] = [96, 95, 97]   # 假跌破平台（平台約 95.5）
    close[-3:] = [101, 103, 104]  # 迅速站回
    dates = pd.date_range("2026-06-02 09:00", periods=n, freq="h")
    df = pd.DataFrame({"date": dates.astype(str), "open": close * 0.995,
                       "max": close * 1.01, "min": close * 0.985,
                       "close": close, "volume": np.full(n, 5000.0)})
    return run_all_indicators(df, "60分")


def test_platform_washout_recovery_detects_the_fake_breakdown():
    df = _frame()
    latest = df.iloc[-1]
    _bias, levels = sd._step6_left_side_platform(df, "60分", latest, [], [], [])

    assert sd._detect_platform_washout_recovery(df, latest, levels, lookback=5) is True


def test_platform_washout_recovery_needs_a_recent_break():
    """一路站在平台之上、從來沒跌破過 → 不是假跌破站回，不該觸發。"""
    df = _frame()
    df.loc[df.index[-6:-3], "close"] = [110.0, 111.0, 112.0]
    latest = df.iloc[-1]
    _bias, levels = sd._step6_left_side_platform(df, "60分", latest, [], [], [])

    assert sd._detect_platform_washout_recovery(df, latest, levels, lookback=5) is False


def test_platform_washout_recovery_needs_to_be_back_above():
    """跌破之後還沒站回去（還在平台下）→ 不觸發。"""
    df = _frame()
    df.loc[df.index[-1], "close"] = 90.0
    latest = df.iloc[-1]
    _bias, levels = sd._step6_left_side_platform(df, "60分", latest, [], [], [])

    assert sd._detect_platform_washout_recovery(df, latest, levels, lookback=5) is False


def test_no_support_levels_is_not_a_crash():
    assert sd._detect_platform_washout_recovery(_frame(), _frame().iloc[-1], None, 5) is False


# ------------------------------------------------------------------
# 端到端：同一份資料，開關決定是賣出減碼還是試單買進
# ------------------------------------------------------------------
def test_end_to_end_switch_off_is_still_a_sell(trial_cfg, monkeypatch):
    """這就是 2026-12-27 之前的輸出，使用者回報的那個「買訊完全沒出來」。"""
    monkeypatch.setitem(trial_cfg, "allow_below_key_ma", False)
    verdict = sd.evaluate_timeframe(_frame(), "60分")

    assert verdict.conclusion == "賣出減碼"


def test_end_to_end_switch_on_produces_a_trial_buy():
    verdict = sd.evaluate_timeframe(_frame(), "60分")

    assert verdict.conclusion == "買進"
    assert any("試單" in c for c in verdict.caveats)
    # 出場條件要寫在提示裡——課程講的三條（平台過不去／今開沒站穩／
    # 日線跌破20MA且大盤偏弱）是這筆單的風險控制，不能只給一個「買進」
    assert any("出場" in c or "先出" in c for c in verdict.caveats)

"""大盤空頭時，「頂背離+OBV同步走弱但均線仍偏多」的減碼比例要升級。

來源：2026-12-26 聯合課程（但丁老師）的 SLS 復盤——學員在 17~18 元只出一半
（留 5 成），隨後跳空急殺灌破平均成本。老師直接說「只出一半」是錯誤決定：
技術面與消息面同時出現故意下殺的徵兆時，**至少應該出掉 7 成（只留 2~3 成
觀察）**，空頭架構下甚至完全不留倉。並以莫德納單日 280→220（約 -30%）
提醒高波動標的的瞬間下殺速度。

對應到程式的是 volume_bear_confirm_partial 那個分支（sell_rules.
volume_bear_confirm_requires_ma_sync，2026-10-07 依 60檔/36個月/138筆事件
的回測從「全賣」降級成「分級減碼」）。

⚠️ 分辨情境，不要一概而論：老師罵的 50% 是在**空頭架構**下；這個分支的前提
是**均線仍偏多（生死線未破壞）**，那個 50% 來自 2026-10-07 那份回測
（20日續跌45%／上漲55%、兩端肥尾）。所以升級的條件是大盤多空，不是無條件
把 50% 改成 70%。

⚠️⚠️ 這支測試順便釘住一個**既有的自相矛盾**（2026-12-26 發現，不是這次改出
來的）：同一個分支的 caveat 文字說「建議先減碼50%」，而 suggested_exposure
給的是 30（＝建議只留三成＝出七成）。同一天的兩個輸出互相打架。這次只把
**空頭那半**改成兩者一致（出七成／留2~3成／曝險30），多頭那半維持現狀
不動——把多頭的曝險從 30 放寬到 50 是「拆掉一道保守防線」，證據門檻要比
新增規則更高（gap_levels 與 exposure_rules 那兩次的教訓）。

用法（在專案資料夾內執行，不需要API）：
    python3 -m pytest test_bear_regime_partial_reduce.py -q
"""
import inspect

import pytest

import sop_decision as sd


@pytest.fixture
def reduce_cfg():
    return sd.RULES["sell_rules"]["volume_bear_confirm_partial_reduce"]


def test_config_carries_both_percentages(reduce_cfg):
    """兩個比例都從設定檔來，不寫死在程式裡——要調只動 yaml。"""
    assert reduce_cfg["default_reduce_pct"] == 0.5
    assert reduce_cfg["bear_regime_reduce_pct"] == 0.7


def test_unknown_regime_keeps_current_wording():
    """大盤多空查不到（None）時維持現狀。目前**沒有任何線上呼叫端**會餵這個
    參數，所以 None 才是日常路徑——它必須等同 2026-12-26 之前的行為。"""
    text = sd._partial_reduce_caveat(None)

    assert "50%" in text
    assert "7成" not in text and "70%" not in text


def test_bull_regime_keeps_current_wording():
    text = sd._partial_reduce_caveat("bull")

    assert "50%" in text
    assert "7成" not in text and "70%" not in text


def test_bear_regime_upgrades_to_seventy_percent():
    """空頭：改成出七成、只留2~3成，而且要跟 suggested_exposure=30 對得上
    （這就是上面講的那個矛盾，空頭這半要修好）。"""
    text = sd._partial_reduce_caveat("bear")

    assert "7成" in text
    assert "2~3成" in text
    assert "50%" not in text, "空頭時不該再出現那個會互相打架的50%"
    assert "2026-12-26" in text, "要標明出處，跟其他課程來源的提示一致"


def test_typo_regime_raises_instead_of_silently_meaning_bull():
    """「Bear」「空頭」這類拼錯值不能被當成多頭處理——那會在最該升級減碼的
    時候給出最寬鬆的建議。"""
    for bad in ("Bear", "空頭", "bearish", ""):
        with pytest.raises(ValueError, match="market_regime"):
            sd._partial_reduce_caveat(bad)


def test_evaluate_timeframe_accepts_market_regime_and_defaults_to_none():
    """引擎入口要收得到大盤多空，而且預設 None＝零行為變更。"""
    sig = inspect.signature(sd.evaluate_timeframe)

    assert "market_regime" in sig.parameters
    assert sig.parameters["market_regime"].default is None

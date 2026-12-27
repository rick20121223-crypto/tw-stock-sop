"""OBV 加分的價格確認閘門：量衝出來但價格推不動時，不該給那 1 分。

來源：2026-12-26 聯合課程（但丁老師）——
  「如果今天有量也有價，代表買盤真實推進，自然可以作為參考；但如果看到量
   衝出來、價格卻沒創高或推不動，就代表**有人在調節先跑了**。」

而 _step4_volume() 只看 ma_slope(OBV_MA)：上揚 → +1 分，完全不看價格。

2026-12-27 對照（test_obv_price_divergence.py，61檔 60分封存檔）：
把「OBV上揚」拆成兩組之後，
  A 推得動（上方已無平台壓力） 3,766筆　10根後 +0.54%／50.1%　中位數 +0.08%
  B 推不動（上方仍有平台壓力）12,351筆　10根後 -0.10%／45.6%　中位數 -0.34%
  D 無條件基準                            10根後 +0.15%／47.0%　中位數 -0.19%
**現行規則發出去的加分有 76% 給了 B 組**——該示警的情境反而被獎勵。
用「20根滾動新高」當代理的第一版結論同向，所以不是操作化造成的假象。

⚠️ 預設**關**（price_confirm_gate: false）＝零行為變更。這會改很多檔的分數，
影響面比 2026-12-27 其他改動都大，要先跑 run_paper_backtest 的 45 組對照
再決定要不要開。

⚠️ 只動加分那半，**不動扣分那半**。對照裡 C 組（OBV下彎，現在扣分）20根後
平均 +1.14%、上漲比例 50.5%，兩項都勝過基準，看起來扣分方向也可疑——但那個
優勢集中在 20 根、可能只是跌深反彈，證據強度跟加分那半不同，不該一起改。

用法：python3 -m pytest test_obv_price_confirm_gate.py -q
"""
import numpy as np
import pandas as pd
import pytest

import sop_decision as sd


@pytest.fixture
def volume_cfg():
    return sd.RULES["indicators"]["volume"]


def _rising_obv_df(bars=30):
    """OBV_MA 明確上揚的一段（ma_slope 會判成「上揚」）。"""
    obv = np.linspace(1000.0, 2000.0, bars)
    return pd.DataFrame({
        "close": np.linspace(100.0, 110.0, bars),
        "OBV": obv,
        "OBV_MA": obv,
    })


def _call(df, resistances, gate=None, cfg=None, monkeypatch=None):
    if gate is not None:
        monkeypatch.setitem(cfg, "price_confirm_gate", gate)
    reasons, caveats = [], []
    bias, bear = sd._step4_volume(df, "60分", df.iloc[-1], False, reasons, caveats,
                                   resistance_levels=resistances)
    return bias, reasons, caveats


def test_default_is_off_and_gives_the_bonus_regardless(volume_cfg):
    """預設關＝2026-12-27 之前的行為：不管上方有沒有壓力都給分。"""
    assert volume_cfg.get("price_confirm_gate", False) is False

    df = _rising_obv_df()
    blocked, _r, _c = _call(df, [(999.0, "整理平台")])    # 上方有大壓力
    clear, _r2, _c2 = _call(df, [])

    assert blocked == clear == volume_cfg["rising_bonus"]


def test_gate_on_withholds_the_bonus_when_price_cannot_get_through(volume_cfg, monkeypatch):
    df = _rising_obv_df()
    bias, reasons, caveats = _call(df, [(999.0, "整理平台")], True, volume_cfg, monkeypatch)

    assert bias == 0.0, "推不動時不該給那 1 分"
    assert any("推不動" in c or "調節" in c for c in caveats), "要講清楚為什麼不給分"
    assert not any("量能同步價格" in r for r in reasons), "不該再說量價同步"


def test_gate_on_still_gives_the_bonus_when_price_is_clear(volume_cfg, monkeypatch):
    """上方已無平台壓力＝老師說的「有量也有價」，照給。"""
    df = _rising_obv_df()
    bias, reasons, _c = _call(df, [(50.0, "整理平台")], True, volume_cfg, monkeypatch)  # 壓力在下方

    assert bias == volume_cfg["rising_bonus"]
    assert any("量能同步價格" in r for r in reasons)


def test_gate_on_with_unknown_platform_falls_back_to_current_behaviour(volume_cfg, monkeypatch):
    """算不出平台（資料不足）時維持原行為給分，不要靜默改分數——
    閘門的前提是「知道上方有沒有壓力」，不知道就不該用它去扣分。"""
    df = _rising_obv_df()
    bias, _r, _c = _call(df, None, True, volume_cfg, monkeypatch)

    assert bias == volume_cfg["rising_bonus"]


def test_gate_does_not_touch_the_falling_penalty(volume_cfg, monkeypatch):
    """只動加分那半。OBV 下彎的扣分不受影響（證據強度不同，見模組 docstring）。"""
    obv = np.linspace(2000.0, 1000.0, 30)
    df = pd.DataFrame({"close": np.linspace(110.0, 100.0, 30), "OBV": obv, "OBV_MA": obv})
    monkeypatch.setitem(volume_cfg, "price_confirm_gate", True)
    reasons, caveats = [], []
    bias, _bear = sd._step4_volume(df, "60分", df.iloc[-1], False, reasons, caveats,
                                    resistance_levels=[(999.0, "整理平台")])

    assert bias == volume_cfg["falling_penalty"]


def test_gate_does_not_touch_the_5min_bbi_branch(volume_cfg, monkeypatch):
    """5分線走的是 BBI 分支，跟 OBV 無關，閘門不該插手。"""
    bbi = np.linspace(100.0, 110.0, 30)
    df = pd.DataFrame({"close": bbi, "BBI": bbi})
    monkeypatch.setitem(volume_cfg, "price_confirm_gate", True)
    reasons, caveats = [], []
    bias, _bear = sd._step4_volume(df, "5分", df.iloc[-1], False, reasons, caveats,
                                    resistance_levels=[(999.0, "整理平台")])

    assert bias == volume_cfg["rising_bonus"]

"""CCI 判法開關：現行「突破±100後折返」vs 老師的「只看折返」。

使用者 2026-12-27：「**老師從沒說過 ±100 折返，只看折返**」。
signal_threshold=100 完全是本程式自己加的門檻，不是教材參數。

2026-12-27 對照（test_cci_foldback_vs_threshold.py，61檔；日線由 60分封存檔
聚合，不需API）——**日線上老師的判法明顯勝過現行規則**：

  日線 下跌比例（空方示警，越高越有鑑別力）  1/2/5/10 日
    ①現行（突破±100後折返）  49.9 / 49.7 / 47.4 / 46.8
    ②老師（只看折返向下）    53.1 / 53.3 / 53.2 / 50.6
    ④基準                    49.6 / 49.7 / 50.0 / 50.3
  日線 上漲比例（多方）
    ③老師（只看折返向上）    50.3 / 52.6 / 49.9 / 50.2
    ④基準                    46.7 / 47.8 / 48.4 / 48.7

  ⚠️ 現行規則在日線上**方向是反的**：它標的「賣出示警」之後 10 日平均 +2.90%，
     比基準 +1.27% 還強。那不是賣訊。
  ⚠️ 60分線上兩種判法都沒用（②向下組下跌比例 43~50%，比基準還低）——
     正好印證 2026-12-26 課程「CCI 日線較準、60分看不出來」。

本檔只管「開關切得動、而且關著時零行為變更」。要不要改預設值得先跑
run_paper_backtest 的對照——這會改結論，不是 caveat。

用法：python3 -m pytest test_cci_turn_mode.py -q
"""
import pandas as pd
import pytest

import sop_decision as sd


@pytest.fixture
def cci_cfg():
    return sd.RULES["indicators"]["cci"]


def _df(values):
    return pd.DataFrame({"CCI": values, "close": [100.0] * len(values)})


def _run(df, tf="60分"):
    reasons, caveats = [], []
    alert, bias = sd._step5b_cci(df, tf, df.iloc[-1], reasons, caveats)
    return alert, bias, reasons, caveats


def test_default_mode_is_the_current_threshold_rule(cci_cfg):
    assert cci_cfg.get("signal_mode", "threshold_foldback") == "threshold_foldback"


def test_threshold_mode_needs_the_plus_minus_100_excursion(cci_cfg):
    """現行判法：沒摸過 +100 就不該示警，哪怕 CCI 明顯往下折返。"""
    confirm, lookback, th = cci_cfg["confirm_bars"], cci_cfg["lookback_bars"], cci_cfg["signal_threshold"]
    never_touched = _df([0.0] * 5 + [th - 30] * lookback + [th - 60] * confirm)

    alert, bias, _r, _c = _run(never_touched)

    assert alert is False and bias == 0.0


def test_turn_mode_fires_on_the_turn_without_any_threshold(cci_cfg, monkeypatch):
    """老師的判法：同一段（從沒摸過±100）只要往下折返就示警。"""
    monkeypatch.setitem(cci_cfg, "signal_mode", "turn")
    lookback, th = cci_cfg["lookback_bars"], cci_cfg["signal_threshold"]
    # ⚠️ 轉折要落在**最後一根**：尾巴連續好幾根同值的話，斜率在更早那根就
    # 已經轉下彎，最後一根就不是轉折點了（第一版 fixture 踩過這個坑）。
    turning_down = _df([0.0] * 5 + [th - 30] * lookback + [th - 60])

    alert, bias, reasons, _c = _run(turning_down)

    assert alert is True and bias == -1.0
    assert any("折返" in r for r in reasons)
    assert not any("±100" in r or "+100" in r for r in reasons), "折返模式不該再提那個門檻"


def test_turn_mode_also_has_the_bullish_side(cci_cfg, monkeypatch):
    monkeypatch.setitem(cci_cfg, "signal_mode", "turn")
    turning_up = _df([0.0] * 5 + [-70.0] * cci_cfg["lookback_bars"] + [-40.0])

    alert, bias, _r, caveats = _run(turning_up)

    assert alert is False, "多方折返不該觸發出場示警"
    assert bias == 1.0
    assert any("折返" in c for c in caveats)


def test_turn_mode_still_respects_applicable_timeframes(cci_cfg, monkeypatch):
    """換判法不等於換週期。週線兩種模式都不該出聲。"""
    monkeypatch.setitem(cci_cfg, "signal_mode", "turn")
    df = _df([0.0] * 5 + [70.0] * 3 + [40.0] * 3)

    alert, bias, _r, _c = _run(df, tf="週")

    assert alert is False and bias == 0.0


def test_unknown_mode_raises_instead_of_silently_using_the_old_rule(cci_cfg, monkeypatch):
    monkeypatch.setitem(cci_cfg, "signal_mode", "foldback")
    with pytest.raises(ValueError, match="signal_mode"):
        _run(_df([0.0] * 12))

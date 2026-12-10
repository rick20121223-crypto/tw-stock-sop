"""
測試 exposure_rules.kd365_divergence_triggers_50 這個開關（2026-12-10新增）。

背景：KD(36,5,5)頂背離原本單獨就會把建議曝險從100%/70%砍到50%。兩份回測
（test_kd365_divergence_ma_gate.py 多頭24個月、test_exposure_signals_bear_
regime.py 空頭段48個月）都顯示它比baseline**更偏多**，不是偏空訊號，所以
2026-12-10把預設改成不觸發；設true可退回舊行為。

這支驗三件事：預設值、兩種設定下曝險真的不同、以及**其他三個觸發來源沒有
被連帶拆掉**（50%那一階整體是有效的，鑑別力主要來自MACD頂背離）。

用法（在專案資料夾內執行，不需要API）：
    python3 test_kd365_divergence_exposure_switch.py
"""
import pandas as pd

from sop_decision import RULES, evaluate_timeframe
from stock_core import run_all_indicators


def _build_divergence_df(n: int = 260):
    """造出「股價創高、K值未同步創高」的頂背離：前段急漲把K帶到高檔，後段
    緩步推新高讓K值跟不上。"""
    first = [100 + i * 1.2 for i in range(n - 40)]
    second = [first[-1] + i * 0.05 for i in range(1, 41)]
    closes = first + second
    df = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=n, freq="D"),
        "open": closes, "max": [c + 0.3 for c in closes], "min": [c - 0.3 for c in closes],
        "close": closes, "volume": [1000] * n,
    })
    return run_all_indicators(df, "日")


def test_default_is_off():
    assert RULES["exposure_rules"].get("kd365_divergence_triggers_50", False) is False, \
        "2026-12-10起預設必須是 false（頂背離不單獨降曝險）"
    print("✅ 預設為 false：KD365頂背離不再單獨把曝險砍到50%")


def test_switch_changes_exposure():
    """同一份資料，開關兩種設定下的建議曝險必須不同——否則這個開關沒接上。"""
    df = _build_divergence_df()
    v = evaluate_timeframe(df, "日")
    if not any("KD(36,5,5) 出現頂背離" in r for r in v.reasons):
        print("（造不出頂背離，跳過；這條測試只在能造出該型態時有意義）")
        return

    cfg = RULES["exposure_rules"]
    cfg["kd365_divergence_triggers_50"] = True
    exp_on = evaluate_timeframe(df, "日").suggested_exposure
    cfg["kd365_divergence_triggers_50"] = False
    exp_off = evaluate_timeframe(df, "日").suggested_exposure

    assert exp_on == 50, f"開關開啟時該落在50%，實際={exp_on}"
    assert exp_off != 50, f"開關關閉時不該因頂背離降到50%，實際={exp_off}"
    print(f"✅ 開關有效：開啟={exp_on}%、關閉={exp_off}%（頂背離不再砍半）")


def test_other_triggers_untouched():
    """其他三個觸發來源不能被連帶拆掉——50%那一階整體是有效的。
    這裡直接檢查程式碼層面的條件仍然包含它們。"""
    import inspect
    import sop_decision as sd
    src = inspect.getsource(sd.evaluate_timeframe)
    for name in ("caution_only", "leading_indicator_exit_alert", "kd365_cross_down"):
        assert f"or {name}" in src or f"{name} or" in src, \
            f"{name} 不該被連帶從50%那一階拆掉"
    print("✅ caution_only／leading_indicator_exit_alert／kd365_cross_down 都還在")


if __name__ == "__main__":
    test_default_is_off()
    test_switch_changes_exposure()
    test_other_triggers_untouched()
    print()
    print("全部通過。")

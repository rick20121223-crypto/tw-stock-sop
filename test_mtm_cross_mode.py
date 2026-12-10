"""
測試 indicators.mtm.cross_mode 這個對照開關（見 sop_rules.yaml 該區塊、
sop_decision.py _step5_mtm()）。

背景2026-12-10：老師的MTM判法是「黃線（快線）向下死叉藍線（慢線）」，而本
程式一直判的是「MTM 穿越零軸」。第二條線（MTM_MA）早就由 calc_mtm() 算好，
只被畫在圖上、從沒進判讀。新增 cross_mode 讓兩種判法可以對照，預設仍是
zero_axis（現狀不變）。

這支只驗行為正確與預設不變；兩種模式實際差多少要跑
test_mtm_cross_mode_compare.py（需要Fugle key）。

用法（在專案資料夾內執行，不需要API）：
    python3 test_mtm_cross_mode.py
"""
import pandas as pd

from sop_decision import RULES, _step5_mtm
from stock_core import run_all_indicators


def _build_df(tail_closes, n=120, base=100.0, slope=0.5):
    closes = [base + i * slope for i in range(n - len(tail_closes))] + list(tail_closes)
    df = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=n, freq="h"),
        "open": closes, "max": [c + 0.3 for c in closes], "min": [c - 0.3 for c in closes],
        "close": closes, "volume": [1000] * n,
    })
    return run_all_indicators(df, "60分")


def _alert(df, mode):
    RULES["indicators"]["mtm"]["cross_mode"] = mode
    try:
        reasons = []
        return _step5_mtm(df, "60分", df.iloc[-1], reasons), reasons
    finally:
        RULES["indicators"]["mtm"]["cross_mode"] = "zero_axis"


def test_default_is_zero_axis():
    assert RULES["indicators"]["mtm"].get("cross_mode", "zero_axis") == "zero_axis", \
        "預設必須是 zero_axis（現狀不變）"
    print("✅ 預設模式是 zero_axis，現有行為不受影響")


def test_dual_line_fires_when_fast_below_slow():
    """漲勢末端轉跌：黃線(MTM)掉到藍線(MTM_MA)之下 → 雙線模式該示警。"""
    # 緩漲後急殺幾根，MTM 會先掉破 MTM_MA，但未必已經穿破零軸
    df = _build_df([100 + (120 - 4) * 0.5 - i * 1.0 for i in range(1, 5)])
    latest = df.iloc[-1]
    assert latest["MTM"] < latest["MTM_MA"], "這個案例黃線應該已在藍線之下"

    fired, reasons = _alert(df, "dual_line")
    assert fired and any("死叉藍線" in r for r in reasons), f"預期雙線模式示警，實際={reasons}"
    print("✅ 黃線跌破藍線時，雙線模式正確示警：", reasons[-1])


def test_two_modes_can_disagree():
    """兩種判法在同一根K棒可以給出不同答案——這正是要做對照回測的理由。
    情境是「漲勢減速」：還在漲所以 MTM 仍為正（zero_axis 不示警），但動能
    已經衰退到跌破自己的均線（dual_line 示警）。這也正是老師用雙線的用意：
    零軸要等到真的開始跌才會翻負，雙線在「還在漲但漲不動」就先示警。"""
    n = 120
    fast = [100 + i * 2.0 for i in range(n - 14)]      # 先急漲
    slow = [fast[-1] + i * 0.1 for i in range(1, 15)]  # 再轉為緩漲（動能衰退）
    closes = fast + slow
    df = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=n, freq="h"),
        "open": closes, "max": [c + 0.3 for c in closes], "min": [c - 0.3 for c in closes],
        "close": closes, "volume": [1000] * n,
    })
    df = run_all_indicators(df, "60分")
    latest = df.iloc[-1]
    assert latest["MTM"] > 0, f"這個案例MTM該仍為正，實際={latest['MTM']:.2f}"
    assert latest["MTM"] < latest["MTM_MA"], "這個案例黃線應該已跌破藍線"

    zero_fired, _ = _alert(df, "zero_axis")
    dual_fired, _ = _alert(df, "dual_line")
    assert dual_fired and not zero_fired, \
        f"預期雙線示警、零軸不示警（MTM={latest['MTM']:.2f}仍在零軸上）"
    print(f"✅ 漲勢減速時兩種判法不一致（MTM={latest['MTM']:.2f}>0 零軸不示警、"
          f"但已跌破藍線{latest['MTM_MA']:.2f} 雙線示警）——這就是要對照的理由")


def test_dual_line_silent_when_fast_above_slow():
    df = _build_df([100 + (120 - 2) * 0.5 + i * 1.0 for i in range(1, 3)])
    latest = df.iloc[-1]
    assert latest["MTM"] >= latest["MTM_MA"], "這個案例黃線應該還在藍線之上"
    fired, _ = _alert(df, "dual_line")
    assert not fired, "黃線仍在藍線之上時不該示警"
    print("✅ 黃線仍在藍線之上時，雙線模式正確不示警")


if __name__ == "__main__":
    test_default_is_zero_axis()
    test_dual_line_fires_when_fast_below_slow()
    test_two_modes_can_disagree()
    test_dual_line_silent_when_fast_above_slow()
    print()
    print("全部通過。")

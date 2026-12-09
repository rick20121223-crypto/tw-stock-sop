"""
測試「60分MA120~MA240長線多空區間（下跌方向）」規則（見 sop_rules.yaml
indicators.min60_long_term_zone、sop_decision.py
_step2_60min_long_term_zone()）。

這條規則補的是既有規則的空白：上漲方向有 min60_turtle_confirm（20+120+240
三線同步站上加分），下跌方向只有「實質跌破MA240」會被 key_ma_down_veto
抓到，中間那段「已經跌進120~240區間、但240MA還沒破」原本完全不會出聲。

跟 min60_warning_zone 同一套設計：只附加caveats提示，不計入ma_bias、不
影響conclusion，等backtest驗證過才考慮納入評分。

用法（在專案資料夾內執行，不需要API）：
    python3 test_min60_long_term_zone.py
"""
import pandas as pd

from sop_decision import RULES, evaluate_timeframe
from stock_core import run_all_indicators

ZONE_KEYWORD = "長線多空區間"


def _build_df(drop_bars: int, drop_per_bar: float, n: int = 320, slope: float = 0.05):
    """長期緩漲後在最後 drop_bars 根K棒下跌，用來把收盤價擺到指定位置。"""
    closes = [100 + i * slope for i in range(n - drop_bars)]
    last = closes[-1]
    closes += [last - (i + 1) * drop_per_bar for i in range(drop_bars)]
    df = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=n, freq="h"),
        "open": closes, "max": [c + 0.3 for c in closes], "min": [c - 0.3 for c in closes],
        "close": closes, "volume": [1000] * n,
    })
    return run_all_indicators(df, "60分")


def _zone_caveats(df) -> list:
    return [c for c in evaluate_timeframe(df, "60分").caveats if ZONE_KEYWORD in c]


def test_in_zone_triggers():
    """MA240 <= 收盤 < MA120：進入長線多空區間，應該提示。"""
    df = _build_df(drop_bars=5, drop_per_bar=1.0)
    latest = df.iloc[-1]
    assert latest["close"] < latest["MA120"], "這個案例應該要跌破MA120"
    assert latest["close"] >= latest["MA240"], "這個案例不該跌破MA240（才算在區間內）"

    hits = _zone_caveats(df)
    assert len(hits) == 1 and "240MA" in hits[0], f"預期觸發區間提示，實際={hits}"
    print("✅ 跌進120~240區間但240MA未破時，正確提示：", hits[0])


def test_below_ma240_stays_silent():
    """已實質跌破MA240時刻意不出聲——那時 key_ma_down_veto 已經在講同一件
    事（60分的KEY_MA就是MA240），兩邊都出聲就是重複。"""
    df = _build_df(drop_bars=8, drop_per_bar=1.0)
    latest = df.iloc[-1]
    assert latest["close"] < latest["MA240"], "這個案例應該要跌破MA240"

    hits = _zone_caveats(df)
    assert not hits, f"跌破MA240後不該再出聲（交給硬否決），實際={hits}"
    print("✅ 跌破MA240後正確閉嘴，不跟 key_ma_down_veto 重複講同一件事")


def test_above_zone_stays_silent():
    """收盤還在MA120之上（區間之上）時不該提示。"""
    df = _build_df(drop_bars=0, drop_per_bar=0.0)
    latest = df.iloc[-1]
    assert latest["close"] >= latest["MA120"], "這個案例收盤應該還在MA120之上"

    hits = _zone_caveats(df)
    assert not hits, f"還沒跌進區間就不該提示，實際={hits}"
    print("✅ 收盤仍在MA120之上時，正確不提示")


def test_coexists_with_warning_zone():
    """跟 min60_warning_zone（20/60MA）的提示刻意可以並存：依2026-12-09的
    說明，20MA＝短線、60MA＝波段、240MA＝長線，三層分屬不同天期，同時出現
    是「短中長都轉弱」的正確描述，不是互相矛盾的指示。"""
    df = _build_df(drop_bars=5, drop_per_bar=1.0)
    caveats = evaluate_timeframe(df, "60分").caveats
    assert [c for c in caveats if "預警" in c], "這個案例應該也同時觸發20/60MA預警"
    assert [c for c in caveats if ZONE_KEYWORD in c], "這個案例應該同時觸發長線區間提示"
    print("✅ 波段預警與長線區間提示正確並存（分屬不同天期的兩層）")


def test_disabled_flag_suppresses():
    df = _build_df(drop_bars=5, drop_per_bar=1.0)
    RULES["indicators"]["min60_long_term_zone"]["enabled"] = False
    try:
        assert not _zone_caveats(df), "關閉開關後不該有任何區間提示"
        print("✅ 關閉開關後，正確不觸發提示")
    finally:
        RULES["indicators"]["min60_long_term_zone"]["enabled"] = True


def test_does_not_affect_conclusion_or_score():
    """規則目前只進caveats，驗證開關切換時conclusion跟score完全一樣。"""
    df = _build_df(drop_bars=5, drop_per_bar=1.0)

    RULES["indicators"]["min60_long_term_zone"]["enabled"] = True
    v_on = evaluate_timeframe(df, "60分")
    RULES["indicators"]["min60_long_term_zone"]["enabled"] = False
    v_off = evaluate_timeframe(df, "60分")
    RULES["indicators"]["min60_long_term_zone"]["enabled"] = True

    assert v_on.conclusion == v_off.conclusion, "這條規則不該影響conclusion"
    assert v_on.score == v_off.score, "這條規則不該影響score（目前只進caveats）"
    assert v_on.suggested_exposure == v_off.suggested_exposure, "也不該影響建議曝險"
    print(f"✅ 開關不影響conclusion({v_on.conclusion})/score({v_on.score})/"
          f"曝險({v_on.suggested_exposure})，符合「先觀察不評分」的設計")


if __name__ == "__main__":
    test_in_zone_triggers()
    test_below_ma240_stays_silent()
    test_above_zone_stays_silent()
    test_coexists_with_warning_zone()
    test_disabled_flag_suppresses()
    test_does_not_affect_conclusion_or_score()
    print()
    print("全部通過。")

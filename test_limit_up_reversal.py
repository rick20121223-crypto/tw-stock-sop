"""
測試「漲停打開又跌破」規則（見 sop_rules.yaml indicators.limit_up_reversal、
sop_decision.py _detect_limit_up_reversal() / _limit_up_reversal_caveat()）。

來源2026-12-10使用者提供的課程內容：老師明確講「一個漲停價會打開，其實是
非常不好」；聯茂案例在上方還有下彎35MA壓制時出現這個型態，早上9點多就砍掉
七到八成、只留兩成。反過來，鎖死不打開時老師通常當天不急著賣——所以鎖住
那種情況刻意不出聲。

漲停價用近似判定（盤中漲幅/收盤漲幅門檻），不精算tick級距，理由見yaml註解。

跟 min60_warning_zone / min60_long_term_zone 同一套設計：只附加caveats，不
計分、不影響conclusion／score／suggested_exposure。

用法（在專案資料夾內執行，不需要API）：
    python3 test_limit_up_reversal.py
"""
import pandas as pd

from sop_decision import RULES, evaluate_timeframe
from stock_core import run_all_indicators

KEYWORD = "漲停打開"


def _build_df(last_open: float, last_high: float, last_close: float,
               n: int = 300, base: float = 100.0, slope: float = 0.05,
               ma35_down: bool = False):
    """前面造一段趨勢，最後一根K棒用指定的開/高/收。ma35_down=True 時讓前段
    是下跌趨勢，最後一根仍漲停打開——模擬聯茂那種「上方有下彎生死線壓制」。"""
    if ma35_down:
        # 斜率刻意放大：下跌太平緩的話，最後一根反彈1%就又站回MA35之上，
        # 造不出聯茂那種「反彈上去仍被下彎生死線壓在底下」的情境。
        closes = [base + (n - 1 - i) * slope * 10 for i in range(n - 1)]
    else:
        closes = [base + i * slope for i in range(n - 1)]
    prev_close = closes[-1]
    df = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=n, freq="D"),
        "open": closes + [prev_close * (1 + last_open)],
        "max": [c + 0.3 for c in closes] + [prev_close * (1 + last_high)],
        "min": [c - 0.3 for c in closes] + [prev_close * (1 + min(last_close, last_open)) - 0.3],
        "close": closes + [prev_close * (1 + last_close)],
        "volume": [1000] * n,
    })
    return run_all_indicators(df, "日")


def _hits(df) -> list:
    return [c for c in evaluate_timeframe(df, "日").caveats if KEYWORD in c]


def test_level1_opened_but_closed_above_open():
    """漲停打開、但收盤還在今開之上 → 第一級提示（只講打開是警訊）。"""
    df = _build_df(last_open=0.02, last_high=0.10, last_close=0.05)
    hits = _hits(df)
    assert len(hits) == 1, f"預期一則提示，實際={hits}"
    assert "又跌破今開" not in hits[0], f"收盤在今開之上，不該是第二級：{hits[0]}"
    print("✅ 漲停打開但收盤守住今開 → 第一級：", hits[0])


def test_broke_open_without_key_ma_press_is_not_level2():
    """漲停打開＋收破今開，但上方沒有生死線壓制 → 只做紀錄，不升第二級。
    2026-12-10回測：這種情況之後的表現跟「只是打開」幾乎沒差別（20日
    +8.40% vs +7.72%、下跌比例同為42.9%），所以不該下減碼指示。"""
    df = _build_df(last_open=0.06, last_high=0.10, last_close=0.01)
    latest = df.iloc[-1]
    assert latest["close"] >= latest["MA35"], "這個案例收盤應該還在MA35之上"
    hits = _hits(df)
    assert len(hits) == 1 and "又跌破今開" in hits[0], f"預期要提到收破今開，實際={hits}"
    assert "只做紀錄" in hits[0] and "獲利先撤退" not in hits[0], \
        f"沒有生死線壓制時不該下減碼指示：{hits[0]}"
    print("✅ 收破今開但無生死線壓制 → 只做紀錄：", hits[0])


def test_level2_requires_key_ma_press_switch_off():
    """把 level2_requires_key_ma_press 關掉 → 退回2026-12-10之前的行為
    （只要打開＋收破今開就升第二級），供對照用。"""
    df = _build_df(last_open=0.06, last_high=0.10, last_close=0.01)
    RULES["indicators"]["limit_up_reversal"]["level2_requires_key_ma_press"] = False
    try:
        hits = _hits(df)
        assert len(hits) == 1 and "獲利先撤退" in hits[0], f"預期退回第二級，實際={hits}"
        print("✅ 關掉閘門後，正確退回舊行為：", hits[0])
    finally:
        RULES["indicators"]["limit_up_reversal"]["level2_requires_key_ma_press"] = True


def test_level2_mentions_lianmao_case_when_key_ma_presses():
    """生死線下彎且收盤在線下 → 這才是第二級（2026-12-10起的唯一入口），
    文字要點出聯茂案例的砍七到八成。"""
    df = _build_df(last_open=0.06, last_high=0.10, last_close=0.01, ma35_down=True)
    latest = df.iloc[-1]
    assert latest["close"] < latest["MA35"], "這個案例收盤應該在MA35之下"
    hits = _hits(df)
    assert len(hits) == 1 and "七到八成" in hits[0], f"預期提到聯茂案例，實際={hits}"
    print("✅ 上方有下彎生死線壓制時，正確點出課程案例：", hits[0])


def test_locked_limit_up_stays_silent():
    """鎖死沒打開（收盤仍達漲停幅度）→ 刻意不出聲，老師說這種先不急著賣。"""
    df = _build_df(last_open=0.05, last_high=0.10, last_close=0.10)
    assert not _hits(df), "鎖住漲停不該觸發提示"
    print("✅ 漲停鎖死未打開時，正確不出聲")


def test_big_rally_below_threshold_stays_silent():
    """大漲但盤中沒到漲停幅度 → 不觸發。"""
    df = _build_df(last_open=0.02, last_high=0.07, last_close=0.03)
    assert not _hits(df), "盤中漲幅未達門檻不該觸發"
    print("✅ 盤中漲幅未達門檻時，正確不出聲")


def test_disabled_flag_suppresses():
    df = _build_df(last_open=0.06, last_high=0.10, last_close=0.01)
    RULES["indicators"]["limit_up_reversal"]["enabled"] = False
    try:
        assert not _hits(df), "關閉開關後不該有提示"
        print("✅ 關閉開關後，正確不觸發")
    finally:
        RULES["indicators"]["limit_up_reversal"]["enabled"] = True


def test_does_not_affect_conclusion_or_score():
    df = _build_df(last_open=0.06, last_high=0.10, last_close=0.01)
    RULES["indicators"]["limit_up_reversal"]["enabled"] = True
    v_on = evaluate_timeframe(df, "日")
    RULES["indicators"]["limit_up_reversal"]["enabled"] = False
    v_off = evaluate_timeframe(df, "日")
    RULES["indicators"]["limit_up_reversal"]["enabled"] = True

    assert v_on.conclusion == v_off.conclusion, "不該影響conclusion"
    assert v_on.score == v_off.score, "不該影響score"
    assert v_on.suggested_exposure == v_off.suggested_exposure, "不該影響建議曝險"
    print(f"✅ 開關不影響conclusion({v_on.conclusion})/score({v_on.score})/"
          f"曝險({v_on.suggested_exposure})")


if __name__ == "__main__":
    test_level1_opened_but_closed_above_open()
    test_broke_open_without_key_ma_press_is_not_level2()
    test_level2_requires_key_ma_press_switch_off()
    test_level2_mentions_lianmao_case_when_key_ma_presses()
    test_locked_limit_up_stays_silent()
    test_big_rally_below_threshold_stays_silent()
    test_disabled_flag_suppresses()
    test_does_not_affect_conclusion_or_score()
    print()
    print("全部通過。")

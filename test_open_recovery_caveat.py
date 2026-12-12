"""
測試「跌破今開後拉回站穩」規則（見 sop_rules.yaml
indicators.four_key_prices.open_recovery_caveat、sop_decision.py
_detect_open_recovery() / _open_recovery_caveat()）。

這是 open_reversal_caveat（開高走低＋爆量＋收破今開＝主力倒貨）的**多方
鏡像**。來源是使用者2026-12-10提供的課程內容：「急殺隔天…盤中跌破開盤價後
迅速拉回並站穩開盤價之上…就代表當天多方開始接手」。

本程式原本只有空方版，多方鏡像完全沒有——這是2026-12-10盤點出的「既有規則
偏賣方、試單要用的多方零件多半還沒寫」其中一個。

跟 min60_warning_zone / limit_up_reversal 同一套設計：只附加caveats，不計分、
不影響conclusion／score／suggested_exposure。

用法（在專案資料夾內執行，不需要API）：
    python3 test_open_recovery_caveat.py
"""
import pandas as pd

from sop_decision import RULES, evaluate_timeframe
from stock_core import run_all_indicators

KEYWORD = "拉回，收盤站回今開之上"


def _build_df(last_open_pct, last_low_pct, last_close_pct,
               n=300, base=100.0, slope=0.3, prior_crash=True):
    """前面造一段趨勢，最後一根K棒用指定的開/低/收（相對前一根收盤的%）。

    prior_crash=True（預設）會讓**前一根**K棒收黑且跌幅達3%——2026-12-12
    回測後這是觸發的必要條件（無條件套用時觸發率37%、沒有鑑別力，見
    sop_rules.yaml 該區塊的回測數字）。設False可驗證「前一日沒急殺就不
    觸發」。"""
    closes = [base + i * slope for i in range(n - 1)]
    prev = closes[-1]
    o = prev * (1 + last_open_pct)
    lo = prev * (1 + last_low_pct)
    c = prev * (1 + last_close_pct)
    opens = list(closes)
    if prior_crash:
        # 前一根（索引 n-2）做成收黑3%：開盤拉高到 close/0.97
        opens[-1] = closes[-1] / 0.97
    df = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=n),
        "open": opens + [o],
        "max": [x + 0.5 for x in closes] + [max(o, c) + 0.2],
        "min": [x - 0.5 for x in closes] + [lo],
        "close": closes + [c],
        "volume": [1000] * n,
    })
    return run_all_indicators(df, "日")


def _hits(df) -> list:
    return [c for c in evaluate_timeframe(df, "日").caveats if KEYWORD in c]


def test_跌破今開後收回今開之上要提示():
    # 開盤持平、盤中下探2%、收盤站回今開之上
    df = _build_df(last_open_pct=0.0, last_low_pct=-0.02, last_close_pct=0.005)
    latest = df.iloc[-1]
    assert latest["min"] < latest["open"], "前置：盤中該跌破今開"
    assert latest["close"] >= latest["open"], "前置：收盤該站回今開之上"
    hits = _hits(df)
    assert len(hits) == 1, f"預期一則提示，實際={hits}"
    print("✅ 跌破今開後拉回站穩 → 正確提示：", hits[0])


def test_收盤剛好等於今開也算站回():
    """「站穩開盤價之上」用 >= 判定：收平盤在今開上不算失守。"""
    df = _build_df(last_open_pct=0.0, last_low_pct=-0.015, last_close_pct=0.0)
    latest = df.iloc[-1]
    assert latest["close"] == latest["open"]
    assert len(_hits(df)) == 1
    print("✅ 收盤等於今開時仍算站回（用>=判定）")


def test_收盤仍在今開之下不提示():
    """跌破今開但沒收回來——那是空方版 open_reversal 的情境，不是這條。"""
    df = _build_df(last_open_pct=0.0, last_low_pct=-0.02, last_close_pct=-0.01)
    assert not _hits(df), "收盤仍在今開之下不該觸發多方提示"
    print("✅ 跌破今開且沒收回來時，正確不提示（那是空方版的情境）")


def test_盤中沒跌破今開不提示():
    """一路在今開之上——沒有「跌破後拉回」這個轉折，不該提示。"""
    df = _build_df(last_open_pct=0.0, last_low_pct=0.002, last_close_pct=0.01)
    latest = df.iloc[-1]
    assert latest["min"] >= latest["open"]
    assert not _hits(df), "盤中沒跌破今開不該觸發"
    print("✅ 盤中沒跌破今開時，正確不提示")


def test_前一日沒急殺就不觸發():
    """2026-12-12回測後加的情境過濾：無條件套用時觸發率37%、跟baseline沒有
    差別，所以限縮到課程實際講的「急殺隔天」。這條鎖住那個限縮。"""
    df = _build_df(last_open_pct=0.0, last_low_pct=-0.02, last_close_pct=0.005,
                    prior_crash=False)
    latest = df.iloc[-1]
    assert latest["min"] < latest["open"] and latest["close"] >= latest["open"], \
        "前置：型態本身該成立（只差前一日沒急殺）"
    assert not _hits(df), "前一日沒急殺時不該觸發"
    print("✅ 型態成立但前一日沒急殺 → 正確不觸發（限縮到課程脈絡）")


def test_關掉情境過濾可退回舊行為():
    """requires_prior_crash=false 退回2026-12-12之前的無條件行為，供對照。"""
    df = _build_df(last_open_pct=0.0, last_low_pct=-0.02, last_close_pct=0.005,
                    prior_crash=False)
    cfg = RULES["indicators"]["four_key_prices"]["open_recovery_caveat"]
    cfg["requires_prior_crash"] = False
    try:
        assert len(_hits(df)) == 1, "關掉過濾後該退回無條件觸發"
        print("✅ 關掉 requires_prior_crash 後，正確退回舊的無條件行為")
    finally:
        cfg["requires_prior_crash"] = True


def test_disabled_flag_suppresses():
    df = _build_df(last_open_pct=0.0, last_low_pct=-0.02, last_close_pct=0.005)
    cfg = RULES["indicators"]["four_key_prices"]["open_recovery_caveat"]
    cfg["enabled"] = False
    try:
        assert not _hits(df), "關閉開關後不該有提示"
        print("✅ 關閉開關後，正確不觸發")
    finally:
        cfg["enabled"] = True


def test_does_not_affect_conclusion_or_score():
    df = _build_df(last_open_pct=0.0, last_low_pct=-0.02, last_close_pct=0.005)
    cfg = RULES["indicators"]["four_key_prices"]["open_recovery_caveat"]
    cfg["enabled"] = True
    v_on = evaluate_timeframe(df, "日")
    cfg["enabled"] = False
    v_off = evaluate_timeframe(df, "日")
    cfg["enabled"] = True

    assert v_on.conclusion == v_off.conclusion, "不該影響conclusion"
    assert v_on.score == v_off.score, "不該影響score"
    assert v_on.suggested_exposure == v_off.suggested_exposure, "不該影響建議曝險"
    print(f"✅ 開關不影響conclusion({v_on.conclusion})/score({v_on.score})/"
          f"曝險({v_on.suggested_exposure})")


def test_不要求爆量():
    """刻意跟空方版不同：多方這側老師沒提到量，所以低量日也要能觸發。
    若之後回測顯示要加量能過濾，再加——但不要先自己加老師沒講的條件。"""
    df = _build_df(last_open_pct=0.0, last_low_pct=-0.02, last_close_pct=0.005)
    df.loc[df.index[-1], "volume"] = 1  # 極低量
    assert len(_hits(df)) == 1, "低量時也該觸發（不要求爆量）"
    print("✅ 低量日也會觸發——刻意不要求爆量（老師在多方這側沒提到量）")


if __name__ == "__main__":
    test_跌破今開後收回今開之上要提示()
    test_收盤剛好等於今開也算站回()
    test_收盤仍在今開之下不提示()
    test_盤中沒跌破今開不提示()
    test_前一日沒急殺就不觸發()
    test_關掉情境過濾可退回舊行為()
    test_disabled_flag_suppresses()
    test_does_not_affect_conclusion_or_score()
    test_不要求爆量()
    print()
    print("全部通過。")

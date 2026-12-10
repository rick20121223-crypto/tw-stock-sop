"""
測試「5分收破當日開盤價＋同時跌破20MA」規則（見 sop_rules.yaml
indicators.min5_intraday_open_break、sop_decision.py
_step2_min5_intraday_open_break()、stock_core.calc_intraday_day_open()）。

來源2026-12-10使用者提供的課程內容：老師講5分線停損時明確說「當日四關價
（開盤價）**優先**：只要四關價破了、且5分20MA也守不住，就可以提前預判價格
會往下找240~300MA，不必硬扛」。兩個條件是「且」的關係。

這條規則補的是一個結構缺口：四關價的「今開」在分K序列上其實是**那一根
5分K自己的**open（已實測確認），拿去當四關價是錯的值，所以
four_key_prices.applicable_timeframes 只有["日"]。真正的當日開盤價改由
calc_intraday_day_open() 從5分序列本身算出（同一交易日第一根分K的open）。

用法（在專案資料夾內執行，不需要API）：
    python3 test_min5_intraday_open_break.py
"""
import pandas as pd

from sop_decision import RULES, evaluate_timeframe
from stock_core import calc_intraday_day_open, run_all_indicators

# 關鍵字要能跟**多方版**那條區分開：intraday_open_recovery 的提示文字是
# 「盤中曾跌破當日開盤價…後站回之上」，也含「跌破當日開盤價」這幾個字，
# 用那個當濾網會把多方提示也抓進來（這個撞車踩過一次）。空方版的措辭是
# 「收盤跌破當日開盤價」，用這個才唯一。
KEYWORD = "收盤跌破當日開盤價"


BARS_PER_SESSION = 54   # 台股5分K一天約54根（09:00~13:30）


def _session_stamps(day: str, count: int):
    """單一交易日的盤中時間戳（09:00起、每5分鐘一根）。刻意不用跨日的連續
    date_range——那會讓前一天的K棒溢進隔天（午夜之後），groupby就抓錯
    「當天第一根」，這個坑踩過一次。"""
    return pd.date_range(f"{day} 09:00", periods=count, freq="5min", tz="Asia/Taipei")


def _build_5m_df(tail_closes, sessions_before=6, day_open=100.0, drift=0.02):
    """造多個交易日的5分K：前幾天墊資料讓均線算得出來，最後一天開在
    day_open、收在 tail_closes 擺的位置。"""
    stamps, closes = [], []
    base = day_open - 5
    prev_days = [f"2026-12-{d:02d}" for d in range(1, 1 + sessions_before)]
    for day in prev_days:
        day_stamps = _session_stamps(day, BARS_PER_SESSION)
        for s in day_stamps:
            closes.append(base)
            base += drift
            stamps.append(s)

    day_closes = [day_open] + list(tail_closes)
    for s, c in zip(_session_stamps("2026-12-10", len(day_closes)), day_closes):
        stamps.append(s)
        closes.append(c)

    first_idx_of_last_day = len(closes) - len(day_closes)
    df = pd.DataFrame({
        "date": [s.isoformat() for s in stamps],
        "open": [closes[0]] + closes[:-1],
        "max": [c + 0.1 for c in closes],
        "min": [c - 0.1 for c in closes],
        "close": closes,
        "volume": [500] * len(closes),
    })
    # 最後一天第一根的 open 要等於 day_open（當日開盤價）
    df.loc[df.index[first_idx_of_last_day], "open"] = day_open
    return run_all_indicators(df, "5分")


def _hits(df):
    return [c for c in evaluate_timeframe(df, "5分").caveats if KEYWORD in c]


def test_day_open_column_is_the_day_first_bar_open():
    """先驗資料層：當日開盤 必須等於當天第一根分K的open，不是前一根的。"""
    df = _build_5m_df([99.5, 99.0, 98.5], day_open=100.0)
    latest = df.iloc[-1]
    assert latest["當日開盤"] == 100.0, f"當日開盤應為100.0，實際={latest['當日開盤']}"
    print("✅ 當日開盤 正確取到當天第一根5分K的open（100.0）")


def test_fires_when_both_conditions_met():
    df = _build_5m_df([99.0, 98.0, 97.0, 96.0, 95.0], day_open=100.0)
    latest = df.iloc[-1]
    assert latest["close"] < latest["當日開盤"], "這個案例該跌破當日開盤"
    assert latest["close"] < latest["MA20"], "這個案例該同時跌破20MA"
    hits = _hits(df)
    assert len(hits) == 1 and "同時跌破20MA" in hits[0], f"預期觸發，實際={hits}"
    print("✅ 兩個條件同時成立時正確示警：", hits[0])


def test_silent_when_only_day_open_broken():
    """只破當日開盤、20MA還守著 → 不觸發。這條是驗證老師那個「且」真的有
    過濾作用的關鍵案例：drift=0 讓前幾天持平在低位，今天跳空開高後小幅回落
    到開盤價之下，20MA（被前幾天的低價拉低）仍然守得住。"""
    df = _build_5m_df([99.95], day_open=100.0, drift=0.0)
    latest = df.iloc[-1]
    assert latest["close"] < latest["當日開盤"], "這個案例該跌破當日開盤"
    assert latest["close"] >= latest["MA20"], \
        f"這個案例20MA該還守得住（close={latest['close']}、MA20={latest['MA20']}）"
    assert not _hits(df), "只破當日開盤、20MA仍守住時不該示警"
    print("✅ 只破當日開盤但20MA仍守住時，正確不示警")


def test_silent_when_above_day_open():
    df = _build_5m_df([100.5, 101.0], day_open=100.0)
    latest = df.iloc[-1]
    assert latest["close"] >= latest["當日開盤"], "這個案例收盤該在當日開盤之上"
    assert not _hits(df), "收盤在當日開盤之上不該示警"
    print("✅ 收盤仍在當日開盤之上時，正確不示警")


def test_require_ma20_break_switch_off():
    """關掉「且」的要求 → 只破當日開盤就示警（對照模式）。"""
    df = _build_5m_df([99.95], day_open=100.0)
    RULES["indicators"]["min5_intraday_open_break"]["require_ma20_break"] = False
    try:
        hits = _hits(df)
        assert len(hits) == 1 and "對照模式" in hits[0], f"預期對照模式示警，實際={hits}"
        print("✅ 關掉「且」的要求後，只破當日開盤也會示警（對照用）")
    finally:
        RULES["indicators"]["min5_intraday_open_break"]["require_ma20_break"] = True


def test_not_applied_to_other_timeframes():
    """日線不該套這條（日線的四關價本來就有自己的規則）。"""
    n = 260
    closes = [100 + i * 0.1 for i in range(n - 1)] + [80.0]
    df = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=n, freq="D"),
        "open": closes, "max": [c + 0.3 for c in closes], "min": [c - 0.3 for c in closes],
        "close": closes, "volume": [1000] * n,
    })
    d = run_all_indicators(df, "日")
    assert "當日開盤" not in d.columns, "日線不該有當日開盤欄位（它的open本來就是當日開盤）"
    assert not [c for c in evaluate_timeframe(d, "日").caveats if KEYWORD in c], \
        "這條規則不該套到日線"
    print("✅ 日線不套這條規則，也沒有多出當日開盤欄位")


def test_does_not_affect_conclusion_or_score():
    df = _build_5m_df([99.0, 98.0, 97.0, 96.0, 95.0], day_open=100.0)
    cfg = RULES["indicators"]["min5_intraday_open_break"]
    cfg["enabled"] = True
    v_on = evaluate_timeframe(df, "5分")
    cfg["enabled"] = False
    v_off = evaluate_timeframe(df, "5分")
    cfg["enabled"] = True

    assert v_on.conclusion == v_off.conclusion, "不該影響conclusion"
    assert v_on.score == v_off.score, "不該影響score"
    assert v_on.suggested_exposure == v_off.suggested_exposure, "不該影響建議曝險"
    print(f"✅ 開關不影響conclusion({v_on.conclusion})/score({v_on.score})/"
          f"曝險({v_on.suggested_exposure})")


if __name__ == "__main__":
    test_day_open_column_is_the_day_first_bar_open()
    test_fires_when_both_conditions_met()
    test_silent_when_only_day_open_broken()
    test_silent_when_above_day_open()
    test_require_ma20_break_switch_off()
    test_not_applied_to_other_timeframes()
    test_does_not_affect_conclusion_or_score()
    print()
    print("全部通過。")

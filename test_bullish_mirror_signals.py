"""
測試 2026-12-10 新增的兩條「多方鏡像」規則：
  indicators.intraday_open_recovery  盤中跌破當日開盤價後站回之上（60分/5分）
  indicators.mtm_low_golden_cross    60分MTM在零軸之下剛黃金交叉自己的均線

為什麼需要這兩條：既有規則偏賣方——今開轉折只有空方版
（four_key_prices.open_reversal_caveat）、MTM 只有翻空示警（_step5_mtm）。
而試單（entry）要用的正是多方那一半。這是2026-12-10發現「trial 做不起來
不只是參數缺、是零件缺了一半」的那一半。

兩條都刻意用「事件」而不是「狀態」：open_recovery 要求「曾跌破後站回」、
MTM 要求「**剛**交叉」。這是當天三次回測累積的教訓（mtm.cross_mode 把
「維持在藍線之下」當訊號，結果佔了50%的K棒、鑑別力被稀釋）。

用法（在專案資料夾內執行，不需要API）：
    python3 test_bullish_mirror_signals.py
"""
import pandas as pd

from sop_decision import RULES, evaluate_timeframe
from stock_core import run_all_indicators

RECOVERY_KEYWORD = "站回之上"
MTM_KEYWORD = "剛向上黃金交叉"
BARS_PER_SESSION = 54


def _session_stamps(day: str, count: int):
    """單一交易日的盤中時間戳。不用跨日的連續 date_range——那會讓前一天的
    K棒溢進隔天，groupby 就抓錯「當天第一根」（這個坑踩過一次）。"""
    return pd.date_range(f"{day} 09:00", periods=count, freq="5min", tz="Asia/Taipei")


def _build_intraday(last_day_bars, sessions_before=6, flat_price=100.0, tf="5分"):
    """last_day_bars 是 [(open, high, low, close), ...]，只套用在最後一個
    交易日；前幾天用持平價格墊資料讓均線算得出來。"""
    rows = []
    for d in range(1, 1 + sessions_before):
        for s in _session_stamps(f"2026-12-{d:02d}", BARS_PER_SESSION):
            rows.append((s, flat_price, flat_price + 0.1, flat_price - 0.1, flat_price))
    for s, (o, h, l, c) in zip(_session_stamps("2026-12-10", len(last_day_bars)), last_day_bars):
        rows.append((s, o, h, l, c))

    df = pd.DataFrame({
        "date": [r[0].isoformat() for r in rows],
        "open": [r[1] for r in rows],
        "max": [r[2] for r in rows],
        "min": [r[3] for r in rows],
        "close": [r[4] for r in rows],
        "volume": [500] * len(rows),
    })
    return run_all_indicators(df, tf)


def _hits(df, keyword, tf="5分"):
    return [c for c in evaluate_timeframe(df, tf).caveats if keyword in c]


# ---------------- intraday_open_recovery ----------------

def test_recovery_fires_after_dip_below_open():
    """當日曾跌破開盤價、現在收回開盤價之上 → 示警。"""
    bars = [(100.0, 100.2, 99.0, 99.2),    # 開100、殺到99
            (99.2, 100.5, 99.1, 100.3)]     # 拉回站上100
    df = _build_intraday(bars)
    latest = df.iloc[-1]
    assert latest["當日最低"] < latest["當日開盤"], "這個案例當日最低該低於開盤"
    assert latest["close"] >= latest["當日開盤"], "這個案例收盤該站回開盤之上"
    hits = _hits(df, RECOVERY_KEYWORD)
    assert len(hits) == 1, f"預期示警一則，實際={hits}"
    print("✅ 跌破當日開盤後站回 → 正確示警：", hits[0])


def test_recovery_silent_when_never_dipped():
    """全天沒跌破開盤價（開低走高也算沒跌破）→ 不觸發，因為沒有「轉折」。"""
    bars = [(100.0, 101.0, 100.0, 100.8), (100.8, 101.5, 100.5, 101.2)]
    df = _build_intraday(bars)
    latest = df.iloc[-1]
    assert latest["當日最低"] >= latest["當日開盤"], "這個案例不該跌破當日開盤"
    assert not _hits(df, RECOVERY_KEYWORD), "沒跌破過就沒有轉折，不該示警"
    print("✅ 全天未跌破當日開盤時，正確不示警（這條要的是轉折，不是強勢）")


def test_recovery_silent_when_still_below_open():
    """跌破了但還沒站回 → 不觸發（那是空方情境，歸另一條規則管）。"""
    bars = [(100.0, 100.2, 99.0, 99.2), (99.2, 99.5, 98.5, 98.8)]
    df = _build_intraday(bars)
    latest = df.iloc[-1]
    assert latest["close"] < latest["當日開盤"]
    assert not _hits(df, RECOVERY_KEYWORD), "還沒站回開盤之上不該示警"
    print("✅ 跌破後仍未站回時，正確不示警")


def test_recovery_not_applied_to_daily():
    n = 260
    closes = [100 + i * 0.1 for i in range(n)]
    df = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=n, freq="D"),
        "open": closes, "max": [c + 1 for c in closes], "min": [c - 1 for c in closes],
        "close": closes, "volume": [1000] * n,
    })
    d = run_all_indicators(df, "日")
    assert not _hits(d, RECOVERY_KEYWORD, tf="日"), "這條只適用分K"
    print("✅ 日線不套 intraday_open_recovery")


# ---------------- mtm_low_golden_cross ----------------

def _build_60m_for_mtm(tail_closes, sessions_before=8, flat=100.0):
    rows = []
    for d in range(1, 1 + sessions_before):
        for s in pd.date_range(f"2026-12-{d:02d} 09:00", periods=5, freq="h", tz="Asia/Taipei"):
            rows.append((s, flat, flat))
    for s, c in zip(pd.date_range("2026-12-10 09:00", periods=len(tail_closes), freq="h",
                                   tz="Asia/Taipei"), tail_closes):
        rows.append((s, c, c))
    df = pd.DataFrame({
        "date": [r[0].isoformat() for r in rows],
        "open": [r[1] for r in rows],
        "max": [r[1] + 0.2 for r in rows],
        "min": [r[1] - 0.2 for r in rows],
        "close": [r[2] for r in rows],
        "volume": [500] * len(rows),
    })
    return run_all_indicators(df, "60分")


def test_mtm_golden_cross_fires_below_zero():
    """先急跌12根讓MTM掉到零軸之下，再反彈1根讓MTM剛好在最後一根上穿自己的
    均線。參數是數值搜出來的——反彈太多根的話交叉會發生在更早的K棒，最後
    一根就不是「剛交叉」了，這條測試會變成空測。"""
    down = [100 - i * 2.0 for i in range(1, 13)]
    up = [down[-1] + 3.0]
    df = _build_60m_for_mtm(down + up)
    latest, prev = df.iloc[-1], df.iloc[-2]
    assert prev["MTM"] < prev["MTM_MA"], "前一根該還在藍線之下"
    assert latest["MTM"] >= latest["MTM_MA"], "最後一根該剛上穿藍線"
    assert latest["MTM"] < 0, f"交叉該發生在零軸之下，實際MTM={latest['MTM']:.2f}"
    # 2026-12-10回測否決這條規則後預設改為 enabled: false，所以要驗「邏輯
    # 正確」就得在測試裡自己開啟。規則保留不刪是為了日後換更好的操作化
    # 方式可以直接再試（見 sop_rules.yaml 該區塊的回測數字）。
    cfg = RULES["indicators"]["mtm_low_golden_cross"]
    cfg["enabled"] = True
    try:
        hits = _hits(df, MTM_KEYWORD, tf="60分")
    finally:
        cfg["enabled"] = False
    assert len(hits) == 1 and "極端低檔" in hits[0], f"預期示警，實際={hits}"
    print("✅ 零軸之下剛黃金交叉 → 邏輯正確（規則本身預設關閉）：", hits[0])


def test_mtm_rule_is_disabled_by_default():
    """2026-12-10回測否決後，這條規則預設必須是關閉的——偏多訊號但10根K棒後
    報酬 -0.341%／下跌比例52.3%，比baseline差，而且狀態版反而最好。"""
    assert RULES["indicators"]["mtm_low_golden_cross"]["enabled"] is False, \
        "回測否決後預設必須是 false"
    print("✅ mtm_low_golden_cross 預設關閉（回測否決）")


def test_mtm_no_signal_when_merely_above():
    """已經在藍線之上一段時間（不是剛交叉）→ 不觸發。這條是「事件」不是
    「狀態」，正是 mtm.cross_mode 那次失敗要避開的坑。"""
    up = [100 + i * 2.0 for i in range(1, 16)]
    df = _build_60m_for_mtm(up)
    latest, prev = df.iloc[-1], df.iloc[-2]
    assert latest["MTM"] >= latest["MTM_MA"], "這個案例黃線該在藍線之上"
    assert prev["MTM"] >= prev["MTM_MA"], "而且前一根就已經在之上（不是剛交叉）"
    assert not _hits(df, MTM_KEYWORD, tf="60分"), "維持在之上不是訊號，只有剛交叉才是"
    print("✅ 維持在藍線之上（非剛交叉）時正確不示警——事件而非狀態")


# ---------------- 共同：不影響結論 ----------------

def test_neither_affects_conclusion_or_score():
    bars = [(100.0, 100.2, 99.0, 99.2), (99.2, 100.5, 99.1, 100.3)]
    df = _build_intraday(bars)
    cfg = RULES["indicators"]
    # 2026-12-13修：原本結尾把 mtm_low_golden_cross 還原成 True，但它的
    # production 預設是 **False**（2026-12-10回測否決，見該區塊註解），等於
    # 這個測試跑完會把全域 RULES 留在錯誤狀態，污染同一個 pytest session 後面
    # 所有測試。加上沒有 try/finally，assert 一失敗更是直接留著不還原。
    try:
        cfg["intraday_open_recovery"]["enabled"] = True
        cfg["mtm_low_golden_cross"]["enabled"] = True
        v_on = evaluate_timeframe(df, "5分")
        cfg["intraday_open_recovery"]["enabled"] = False
        cfg["mtm_low_golden_cross"]["enabled"] = False
        v_off = evaluate_timeframe(df, "5分")
    finally:
        cfg["intraday_open_recovery"]["enabled"] = True   # 預設 true
        cfg["mtm_low_golden_cross"]["enabled"] = False    # 預設 false

    assert v_on.conclusion == v_off.conclusion, "不該影響conclusion"
    assert v_on.score == v_off.score, "不該影響score"
    assert v_on.suggested_exposure == v_off.suggested_exposure, "不該影響建議曝險"
    print(f"✅ 兩條都不影響conclusion({v_on.conclusion})/score({v_on.score})/"
          f"曝險({v_on.suggested_exposure})")


if __name__ == "__main__":
    test_recovery_fires_after_dip_below_open()
    test_recovery_silent_when_never_dipped()
    test_recovery_silent_when_still_below_open()
    test_recovery_not_applied_to_daily()
    test_mtm_rule_is_disabled_by_default()
    test_mtm_golden_cross_fires_below_zero()
    test_mtm_no_signal_when_merely_above()
    test_neither_affects_conclusion_or_score()
    print()
    print("全部通過。")

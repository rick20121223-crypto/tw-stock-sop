"""
測試2026-12-24新增的「平台壓力挑戰失敗 → 均線跌破確認」提示
（indicators.platform_reject_ma_confirm，見sop_decision.py
_detect_platform_reject_ma_confirm()/_platform_reject_ma_confirm_caveat()）。

來源：但丁老師2026-12-22答覆學生（台積電**期貨**，平台2209元）——
「平台2209元那邊突破又挑戰失敗下殺」「先看平台壓力，後續均線跌破確認」。
⚠️ 2209是期貨價位，不可拿去驗2330現貨，所以這裡一律用合成資料。

confirm_ma與lookback_bars是本repo的選擇、不是老師給的數字；這支測的是
「規則邏輯照寫的那樣動」，不是「這兩個參數選得對」（後者看
test_platform_reject_ma_confirm_backtest.py）。

用合成資料，不需要API，執行：
    python3 test_platform_reject_ma_confirm.py
"""
import pandas as pd

import sop_decision as sd
from sop_decision import RULES
from stock_core import run_all_indicators

PLATFORM = 100.0        # 合成資料裡的平台壓力價位
BASE_CLOSE = 90.0       # 平台之下的背景收盤


def _build_df(n: int = 200) -> pd.DataFrame:
    """造一段「左側有明確整理平台壓力100、近期在平台下方盤整」的日線。

    左側每隔一段就打一次100的轉折高點（至少platform_min_touches次），讓
    _find_platform_support_resistance()把100叢集成「整理平台」壓力。

    ⚠️ 背景的最高價刻意設成跟收盤一樣90.0：走平的K棒每一根都會被
    rolling(center=True)標記成轉折高點，所以背景必然也會叢集出一個「90.0的
    整理平台」。把它壓在90.0、而各測試的今日收盤一律設在90以上，這個平台就
    會被規則的解除條件（最新收盤已站上該平台）濾掉，不會干擾100那個平台。
    各測試若把今日收盤設到90以下，90那個平台就會開始產生事件——合成資料的
    使用前提，不是規則本身的限制。
    """
    closes = [BASE_CLOSE] * n
    highs = list(closes)
    # 左側的平台觸碰點：擺在回看窗口(日線60根)內、且避開exclude_recent_bars(5)
    # 與pivot_window(5)的邊界，確保三個都能被認成轉折高點。
    for off in (55, 42, 28):
        if off < n:
            highs[n - 1 - off] = PLATFORM
    df = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=n, freq="B"),
        "open": closes, "max": highs, "min": [c - 0.3 for c in closes],
        "close": closes, "volume": [1000] * n,
    })
    return run_all_indicators(df, "日")


def _set(df: pd.DataFrame, offset: int, close=None, high=None, ma=None) -> None:
    """offset=0是今天（最後一筆）。只覆寫傳入的欄位。"""
    idx = df.index[-1 - offset]
    if close is not None:
        df.loc[idx, "close"] = close
    if high is not None:
        df.loc[idx, "max"] = high
    if ma is not None:
        df.loc[idx, RULES["indicators"]["platform_reject_ma_confirm"]["confirm_ma"]] = ma


def _lookback() -> int:
    return int(RULES["indicators"]["platform_reject_ma_confirm"]["lookback_bars"])


def _stage1_offset() -> int:
    """把第一階段事件擺在回看窗口裡**最舊**的那一根（offset=lookback-1），
    讓第二階段有最長的後續可以觀察。用設定值推導而不是寫死，lookback_bars
    之後再調（回測後已從5改成3）測試才不會跟著壞掉。"""
    return _lookback() - 1


def _ma_col() -> str:
    return RULES["indicators"]["platform_reject_ma_confirm"]["confirm_ma"]


def _flat_ma(df: pd.DataFrame, value: float) -> None:
    """把確認均線整條壓成固定值，讓「站上/跌破均線」只由close決定。"""
    df[_ma_col()] = value


def test_platform_is_found():
    """前提檢查：背景資料真的產得出100這個『整理平台』壓力，否則下面每一個
    測試都會因為「根本沒有平台」而空過。"""
    df = _build_df()
    levels = sd._find_platform_support_resistance(df, "日", df.iloc[-1])
    assert levels is not None, "左側資料不足，合成資料沒造好"
    _supports, resistances = levels
    platforms = [r for r, src in resistances if src == sd._PLATFORM_LABEL]
    assert any(abs(r - PLATFORM) < 1.0 for r in platforms), \
        f"沒抓到100附近的整理平台壓力，實際={resistances}"
    print("✅ 前提：合成資料的整理平台壓力100有被抓到")


def test_stage1_rejected_test():
    """a. 測試失敗：最高價進入平台容忍帶、收盤仍在壓力下方。"""
    df = _build_df()
    _flat_ma(df, 80.0)                      # 均線遠在收盤之下，不會誤觸第二階段
    _set(df, _stage1_offset(), high=99.0, close=95.0)   # 打到99（100*0.98之上）、收95
    detail = sd._detect_platform_reject_ma_confirm(df, "日", df.iloc[-1])
    assert detail is not None, "測試失敗型沒被偵測到"
    assert detail["stage1_kind"] == "測試失敗", detail["stage1_kind"]
    assert abs(detail["platform"] - PLATFORM) < 1.0, detail["platform"]
    assert detail["confirmed"] is False, "沒有均線跌破，不該算第二階段確認"
    print("✅ a. 測試失敗（盤中碰到平台壓力、收盤未過）→ 第一階段成立")


def test_stage1_failed_breakout():
    """b. 突破失敗：曾收盤站上平台壓力，之後收盤又跌回壓力下方。"""
    df = _build_df()
    _flat_ma(df, 80.0)
    _set(df, _stage1_offset(), high=103.0, close=102.0)   # 窗口最舊那根收盤站上平台
    _set(df, _stage1_offset() - 1, close=96.0)            # 之後收盤跌回平台下方
    detail = sd._detect_platform_reject_ma_confirm(df, "日", df.iloc[-1])
    assert detail is not None, "突破失敗型沒被偵測到"
    assert detail["stage1_kind"] == "突破失敗", detail["stage1_kind"]
    assert detail["confirmed"] is False
    print("✅ b. 突破失敗（曾收盤站上又跌回）→ 第一階段成立")


def test_stage2_confirmed():
    """第二階段：第一階段成立後，收盤由均線之上跌到均線之下。"""
    df = _build_df()
    _flat_ma(df, 94.0)                       # 確認均線固定94
    _set(df, _stage1_offset(), high=99.0, close=95.0)   # 第一階段：測試失敗，收95（94之上）
    for off in range(1, _stage1_offset()):              # 中間幾天收盤仍守在均線之上，
        _set(df, off, close=95.0)                       # 讓「跌破」只可能發生在今天
    _set(df, 0, close=92.0)                   # 今天收92，跌破94 → 第二階段確認
    detail = sd._detect_platform_reject_ma_confirm(df, "日", df.iloc[-1])
    assert detail is not None
    assert detail["confirmed"] is True, f"第二階段沒確認：{detail}"
    assert detail["never_above_ma"] is False
    assert detail["confirm_date"] == str(df["date"].iloc[-1])[:10], detail["confirm_date"]

    caveats = []
    sd._platform_reject_ma_confirm_caveat(detail, caveats)
    assert len(caveats) == 1, caveats
    assert "均線跌破確認" in caveats[0], caveats[0]
    for must in (f"{PLATFORM:.2f}", detail["stage1_date"], f"{detail['close']:.2f}",
                 f"{detail['ma_value']:.2f}", "僅提示，不計分、不改變結論"):
        assert must in caveats[0], f"提示文字缺少 {must}：{caveats[0]}"
    print("✅ 第二階段（收盤由均線之上跌到之下）確認，提示文字含平台/日期/收盤/均線")


def test_cleared_when_close_back_above_platform():
    """解除：最新收盤重新站上平台壓力 → 兩階段都清除。"""
    df = _build_df()
    _flat_ma(df, 94.0)
    _set(df, _stage1_offset(), high=99.0, close=95.0)   # 第一階段成立
    _set(df, _stage1_offset() - 1, close=92.0)          # 第二階段也確認過
    _set(df, 0, close=101.0, high=101.5)      # 今天收盤重新站上平台100
    detail = sd._detect_platform_reject_ma_confirm(df, "日", df.iloc[-1])
    assert detail is None, f"收盤重新站上平台時應全部解除，實際={detail}"
    print("✅ 解除：最新收盤重新站上平台壓力 → 兩階段都清除")


def test_never_above_ma_noted():
    """期間收盤從未站上該均線 → 不算第二階段，文字註明「均線本來就未站上」。"""
    df = _build_df()
    _flat_ma(df, 98.0)                        # 均線98，背景收盤90一直在線下
    _set(df, _stage1_offset(), high=99.0, close=95.0)   # 第一階段：測試失敗（95 < 98）
    detail = sd._detect_platform_reject_ma_confirm(df, "日", df.iloc[-1])
    assert detail is not None
    assert detail["never_above_ma"] is True, detail
    assert detail["confirmed"] is False, "從未站上均線就不該算第二階段確認"

    caveats = []
    sd._platform_reject_ma_confirm_caveat(detail, caveats)
    assert "均線本來就未站上" in caveats[0], caveats[0]
    assert "僅提示，不計分、不改變結論" in caveats[0]
    print("✅ 均線本來就未站上：不算第二階段，文字另外註明")


def test_insufficient_data():
    """資料不足（左側算不出平台）→ 回傳None，不丟例外。"""
    df = _build_df(n=15)
    assert sd._detect_platform_reject_ma_confirm(df, "日", df.iloc[-1]) is None
    # 連K棒都少於lookback_bars的極端情形
    tiny = _build_df(n=3)
    assert sd._detect_platform_reject_ma_confirm(tiny, "日", tiny.iloc[-1]) is None
    print("✅ 資料不足時回傳None、不丟例外")


def test_not_applicable_to_other_timeframes():
    df = _build_df()
    _flat_ma(df, 80.0)
    _set(df, _stage1_offset(), high=99.0, close=95.0)
    for tf in ("週", "60分", "5分"):
        assert sd._detect_platform_reject_ma_confirm(df, tf, df.iloc[-1]) is None, tf
    print("✅ 只適用日線，週/60分/5分不觸發")


def test_dedup_with_existing_resistance_test_caveat():
    """與Step6「測試壓力未過」同日同價位時不重複講同一件事。"""
    df = _build_df()
    _flat_ma(df, 80.0)
    _set(df, 0, high=99.0, close=95.0)        # 事件日＝今天，種類＝測試失敗
    detail = sd._detect_platform_reject_ma_confirm(df, "日", df.iloc[-1])
    assert detail is not None and detail["stage1_is_today"] is True

    existing = [f"⚠️ 測試壓力未過：盤中最高（99.00）已碰到左側整理平台壓力約 "
                f"{PLATFORM:.2f}，但收盤（95.00）仍在壓力下方（僅提示，不影響壓力扣分）"]
    caveats = list(existing)
    sd._platform_reject_ma_confirm_caveat(detail, caveats)
    assert caveats == existing, f"同日同價位的測試失敗不該再加一條：{caveats}"

    # 但第二階段已確認時，均線跌破是那條完全沒講的新資訊 → 仍要出聲
    df2 = _build_df()
    _flat_ma(df2, 94.0)
    _set(df2, _stage1_offset(), high=99.0, close=95.0)   # 先有一次第一階段（收95在94之上）
    _set(df2, 0, high=99.0, close=92.0)        # 今天又測一次壓力，且收盤跌破均線
    detail2 = sd._detect_platform_reject_ma_confirm(df2, "日", df2.iloc[-1])
    assert detail2 is not None and detail2["confirmed"] is True, detail2
    caveats2 = list(existing)
    sd._platform_reject_ma_confirm_caveat(detail2, caveats2)
    assert len(caveats2) == 2, caveats2

    # 「同一價位」比對不能被子字串誤中：1100.00裡面含有100.00
    other_level = ["⚠️ 測試壓力未過：盤中最高（1099.00）已碰到左側整理平台壓力約 "
                   "1100.00，但收盤（95.00）仍在壓力下方（僅提示，不影響壓力扣分）"]
    caveats3 = list(other_level)
    sd._platform_reject_ma_confirm_caveat(detail, caveats3)
    assert len(caveats3) == 2, f"不同價位不該被當成同一件事：{caveats3}"
    print("✅ 與「測試壓力未過」同日同價位時不重複；第二階段確認時仍出聲；"
          "不同價位不誤判")


def test_disabled_output_identical():
    """enabled=false 時輸出與改動前完全相同（一個字都不加）。"""
    df = _build_df()
    _flat_ma(df, 94.0)
    _set(df, _stage1_offset(), high=99.0, close=95.0)
    _set(df, 0, close=92.0)
    cfg = RULES["indicators"]["platform_reject_ma_confirm"]
    original = cfg["enabled"]
    try:
        cfg["enabled"] = False
        assert sd._detect_platform_reject_ma_confirm(df, "日", df.iloc[-1]) is None
        caveats = []
        sd._platform_reject_ma_confirm_caveat(
            sd._detect_platform_reject_ma_confirm(df, "日", df.iloc[-1]), caveats)
        assert caveats == [], caveats
        # 整條evaluate_timeframe也不能多出任何提示
        off = sd.evaluate_timeframe(df, "日")
        cfg["enabled"] = True
        on = sd.evaluate_timeframe(df, "日")
    finally:
        cfg["enabled"] = original
    assert off.conclusion == on.conclusion and off.score == on.score, \
        f"開關不該改結論/分數：off={off.conclusion}/{off.score} on={on.conclusion}/{on.score}"
    added = [c for c in on.caveats if c not in off.caveats]
    assert all("平台壓力挑戰失敗" in c for c in added), added
    assert [c for c in off.caveats if "平台壓力挑戰失敗" in c] == [], \
        "enabled=false時不該出現本規則的任何文字"
    print(f"✅ enabled=false輸出與改動前相同；enabled=true只多出{len(added)}條caveat、"
          "conclusion與score不變")


if __name__ == "__main__":
    test_platform_is_found()
    test_stage1_rejected_test()
    test_stage1_failed_breakout()
    test_stage2_confirmed()
    test_cleared_when_close_back_above_platform()
    test_never_above_ma_noted()
    test_insufficient_data()
    test_not_applicable_to_other_timeframes()
    test_dedup_with_existing_resistance_test_caveat()
    test_disabled_output_identical()
    print("\n全部通過")

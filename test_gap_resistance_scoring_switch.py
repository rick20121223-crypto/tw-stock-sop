"""
測試 gap_levels.resistance_participates_in_scoring 這個開關本身的行為
（見 sop_rules.yaml indicators.left_side_platform.gap_levels）。

用合成K棒，不需要API。驗證三件事：
1. 預設（false）：未回補向下跳空缺口就算被盤中高點測到，也完全不碰bias
   ——缺口只出「測試壓力未過」提示。
2. 打開（true）：同一組資料，缺口會進到Step6挑「最近壓力」的候選清單，
   觸發 resistance_penalty。
3. gap_levels.enabled=false：不論上面那個開關怎麼設，缺口完全不參與，
   bias與提示都退回舊行為。

跨股票的實際效果比較在 test_gap_resistance_scoring_compare.py（及其 _wide 版）。

用法（在專案資料夾內執行）：
    python3 test_gap_resistance_scoring_switch.py
"""
import pandas as pd

from sop_decision import RULES, _find_unfilled_gap_levels, _step6_left_side_platform


def _build_gap_resistance_case():
    """合成30根日K：前6根在100附近，第7根(index6)整根跳到80附近，形成
    向下跳空（昨低99.5 vs 今高80.5），回補線＝99.5，之後再也沒有K棒的
    最高價碰到99.5。最後一根盤中衝到98.0（距99.5約1.5%，落在2%容忍帶內）
    但收97.0仍在缺口下方，且今開95.0未過昨高96.0——符合resistance_penalty
    的兩個觸發條件（注意那個條件是嚴格小於，今開跟昨高相等不算）。
    前高(單次觸及)刻意拉到100.5、距今日高98.0約2.49%、落在容忍帶外，
    所以開關關著時不該有任何扣分。"""
    n = 30
    highs = [100.5] * 6 + [80.5] + [85.0] * (n - 7)
    lows = [99.5] * 6 + [79.5] + [84.0] * (n - 7)
    closes = [100.0] * 6 + [80.0] + [84.5] * (n - 7)
    opens = list(closes)

    opens[-2], closes[-2], highs[-2], lows[-2] = 85.0, 95.0, 96.0, 84.0
    opens[-1], closes[-1], highs[-1], lows[-1] = 95.0, 97.0, 98.0, 94.5

    df = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=n),
        "open": opens, "max": highs, "min": lows, "close": closes,
    })
    latest = df.iloc[-1].copy()
    latest["今開"] = opens[-1]
    latest["昨高"] = highs[-2]
    return df, latest


def _run(df, latest):
    reasons, caveats = [], []
    bias, _supports = _step6_left_side_platform(df, "日", latest, False, reasons, caveats)
    return bias, reasons, caveats


def test_gap_is_detected_as_unfilled_resistance():
    df, _latest = _build_gap_resistance_case()
    _supports, resistances = _find_unfilled_gap_levels(df, "日")
    assert resistances, "應該要抓到一個未回補的向下跳空缺口"
    level, src = resistances[0]
    assert abs(level - 99.5) < 1e-9, f"缺口回補線應該是昨低99.5，實際={level}"
    assert "缺口" in src, f"來源標籤應該標明是缺口，實際={src}"
    print("✅ 缺口偵測正確：", resistances)


def test_default_switch_off_does_not_score():
    cfg = RULES["indicators"]["left_side_platform"]["gap_levels"]
    original = cfg.get("resistance_participates_in_scoring", False)
    cfg["resistance_participates_in_scoring"] = False
    try:
        df, latest = _build_gap_resistance_case()
        bias, reasons, caveats = _run(df, latest)
        assert bias == 0.0, f"開關關著時缺口不該影響bias，實際bias={bias}"
        assert not any("宜獲利了結不凹單" in r for r in reasons), \
            f"開關關著時不該觸發壓力扣分的reasons，實際={reasons}"
        assert any("測試壓力未過" in c for c in caveats), \
            f"開關關著時仍應該出「測試壓力未過」提示，實際caveats={caveats}"
        print("✅ 預設（false）：缺口只出提示、不計分")
    finally:
        cfg["resistance_participates_in_scoring"] = original


def test_switch_on_triggers_resistance_penalty():
    cfg = RULES["indicators"]["left_side_platform"]
    gap_cfg = cfg["gap_levels"]
    original = gap_cfg.get("resistance_participates_in_scoring", False)
    gap_cfg["resistance_participates_in_scoring"] = True
    try:
        df, latest = _build_gap_resistance_case()
        bias, reasons, _caveats = _run(df, latest)
        assert bias == cfg["resistance_penalty"], \
            f"開關打開時缺口壓力應該觸發resistance_penalty，實際bias={bias}"
        assert any("缺口" in r and "宜獲利了結不凹單" in r for r in reasons), \
            f"reasons應該說明是缺口壓力觸發的，實際={reasons}"
        print("✅ 打開（true）：缺口壓力觸發resistance_penalty：", reasons)
    finally:
        gap_cfg["resistance_participates_in_scoring"] = original


def test_gap_levels_disabled_keeps_old_behavior():
    gap_cfg = RULES["indicators"]["left_side_platform"]["gap_levels"]
    original_enabled = gap_cfg.get("enabled", True)
    original_scoring = gap_cfg.get("resistance_participates_in_scoring", False)
    gap_cfg["enabled"] = False
    gap_cfg["resistance_participates_in_scoring"] = True   # 連同開著也不該有作用
    try:
        df, latest = _build_gap_resistance_case()
        bias, reasons, caveats = _run(df, latest)
        assert bias == 0.0, f"gap_levels關閉後bias應為0，實際={bias}"
        gap_hints = [t for t in reasons + caveats if "缺口" in t]
        assert not gap_hints, f"gap_levels關閉後不該有任何缺口相關文字，實際={gap_hints}"
        print("✅ gap_levels=false：完全退回舊行為")
    finally:
        gap_cfg["enabled"] = original_enabled
        gap_cfg["resistance_participates_in_scoring"] = original_scoring


def test_escalated_caveat_fires_on_gap_with_failed_prev_high():
    """升級版提示（2026-12-09）：壓力來源是未回補缺口、且今開未過昨高時，
    改出講得更清楚的那一條；關掉開關就退回中性版。兩個版本都保留
    「測試壓力未過」這幾個字，方便用同一個關鍵字比對。"""
    gap_cfg = RULES["indicators"]["left_side_platform"]["gap_levels"]
    original = gap_cfg.get("resistance_escalated_caveat", True)
    df, latest = _build_gap_resistance_case()
    try:
        gap_cfg["resistance_escalated_caveat"] = True
        bias, _reasons, caveats = _run(df, latest)
        assert bias == 0.0, f"升級版仍然不該計分，實際bias={bias}"
        hits = [c for c in caveats if "測試壓力未過" in c]
        assert len(hits) == 1, f"同一天不該同時出現兩種版本的壓力提示，實際={hits}"
        assert "缺口級" in hits[0], f"預期出升級版，實際={hits[0]}"
        assert "不加碼" in hits[0] and "99.50" in hits[0], \
            f"升級版應該給出「不加碼」與回補線價位，實際={hits[0]}"

        gap_cfg["resistance_escalated_caveat"] = False
        _bias, _reasons, caveats_off = _run(df, latest)
        hits_off = [c for c in caveats_off if "測試壓力未過" in c]
        assert len(hits_off) == 1 and "缺口級" not in hits_off[0], \
            f"關掉後應該退回中性版，實際={hits_off}"
        print("✅ 升級版提示開/關行為正確")
    finally:
        gap_cfg["resistance_escalated_caveat"] = original


if __name__ == "__main__":
    test_gap_is_detected_as_unfilled_resistance()
    test_default_switch_off_does_not_score()
    test_switch_on_triggers_resistance_penalty()
    test_gap_levels_disabled_keeps_old_behavior()
    test_escalated_caveat_fires_on_gap_with_failed_prev_high()

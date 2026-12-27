"""平台優先：收盤守住左側平台時，單憑「生死線下彎且跌破」不得判賣出減碼。

來源：2026-12-26 聯合課程（但丁老師）。老師對平台與均線的關係講了三件事：
  ①「平台是一個區間，絕對不是單一條線」
  ②「價格附近還沒有均線提供保護時，平台的支撐與壓力參考度非常大」
  ③出場條件是「平台**過不去** **且** 跌破關鍵均線」——是「且」，不是「或」
使用者 2026-12-27 也明確指示「平台的觀念優先」。

現況（2026-12-27 查 data/sop_rule_conflicts.csv）：515 筆「收盤守住平台、但
均線下彎」的衝突案例裡，**470 筆被判成賣出減碼**。那正好是老師說要用「且」
的情境卻被當成「或」在處理。

這條規則做的事很小：平台還守著的時候，key_ma_down_veto 不再單獨把結論打成
賣出減碼，改成**觀望**。刻意不改成買進——老師說的是「結合使用」，平台守住只
代表賣出條件還沒湊齊，不代表可以進場；要進場得走試單那條路
（test_trial_entry_below_key_ma.py），它另外要求假跌破站回＋指標轉強。

⚠️ 其他 hard_sell 原因（四關價破底／MACD死叉確認／頂背離+OBV／KD365 Double
Check）不受影響——老師講的「且」只針對平台與關鍵均線這一組。

用法（在專案資料夾內執行，不需要API）：
    python3 -m pytest test_platform_priority_over_key_ma.py -q
"""
import pytest

import sop_decision as sd


@pytest.fixture
def platform_cfg():
    return sd.RULES["indicators"]["left_side_platform"]


def _ok(**over):
    base = dict(key_ma_down_veto=True, other_hard_sell=False,
                platform_held=True, trial_entry=False)
    base.update(over)
    return base


def test_platform_held_blocks_the_key_ma_only_sell():
    assert sd._platform_priority_override(**_ok()) is True


def test_platform_broken_lets_the_sell_through():
    """平台也破了＝老師說的「且」兩邊都成立 → 該出場就出場。"""
    assert sd._platform_priority_override(**_ok(platform_held=False)) is False


def test_other_hard_sell_reasons_are_untouched():
    """「且」只針對平台 vs 關鍵均線這一組。四關價破底、死叉確認等
    不在這條規則的管轄範圍。"""
    assert sd._platform_priority_override(**_ok(other_hard_sell=True)) is False


def test_does_nothing_without_a_key_ma_veto():
    assert sd._platform_priority_override(**_ok(key_ma_down_veto=False)) is False


def test_trial_entry_takes_precedence():
    """試單已經成立時由試單那條路決定（結論是買進），這條不要插手
    ——兩條規則同時改結論會變成誰後跑誰贏。"""
    assert sd._platform_priority_override(**_ok(trial_entry=True)) is False


def test_switch_can_restore_the_old_behaviour(platform_cfg, monkeypatch):
    """關掉就完全退回 2026-12-27 之前的行為（平台守住也照樣判賣出減碼）。"""
    monkeypatch.setitem(platform_cfg, "priority_over_key_ma", False)
    assert sd._platform_priority_override(**_ok()) is False


def test_switch_defaults_to_on(platform_cfg):
    """使用者 2026-12-27 指示「平台的觀念優先」，所以預設開著。"""
    assert platform_cfg["priority_over_key_ma"] is True

"""
通知信要分得出「試單」與「波段買進」，也要分得出「規則改了」與「行情變了」。

2026-12-29：試單例外（sop_decision._trial_entry_override）成立時日線結論也是
「買進」，信裡只寫四類分類，會被誤認為波段買進而重押。另外 2026-12-27 規則
改版後，同一根日K、同一個收盤價的分類變了，信裡看起來卻像行情異動。

兩者都只改「信怎麼顯示」：classify_final()、「最終建議」、signal_log.csv 與
signal_changes.csv 的分類一律維持四類原文，下面有反向測試守著。

用法（不需要API）：
    python3 -m pytest test_notify_email_trial_label.py -q
"""
import csv
import json

import pytest

import notify_email
import sop_decision as sd
from test_trial_entry_below_key_ma import _frame


EXIT_KEYWORDS = ["平台過不去", "開盤價沒站穩", "日線跌破20MA且大盤整體偏弱"]
RULE_NOTE = "規則更新造成，非行情變化"


# ------------------------------------------------------------------
# 判讀層：旗標要能從 evaluate_timeframe 一路傳到各週期明細
# ------------------------------------------------------------------
def test_trial_flag_reaches_detail_without_changing_final_text():
    verdict = sd.evaluate_timeframe(_frame(), "60分")
    result = sd.combine_timeframes({"60分": verdict})

    assert result["各週期明細"]["60分"]["試單"] is True
    assert result["最終建議"] == "買進"


def test_non_trial_verdict_is_not_flagged(monkeypatch):
    monkeypatch.setitem(sd.RULES["entry_rules"]["trial"], "allow_below_key_ma", False)
    verdict = sd.evaluate_timeframe(_frame(), "60分")

    assert sd.combine_timeframes({"60分": verdict})["各週期明細"]["60分"]["試單"] is False


# ------------------------------------------------------------------
# _check_long：只認日線的試單，而且最終分類真的是買進
# ------------------------------------------------------------------
@pytest.mark.parametrize("final, trial_by_tf, expected", [
    ("買進", {"日": True}, True),
    ("買進", {"日": False}, False),
    ("買進", {"日": False, "60分": True}, False),
    # 日線是試單、但被短天期或週線否決 → 信裡不能還寫買進
    ("長線續抱、短線先出場（日為主）", {"日": True}, False),
    ("賣出減碼（週結構已轉弱，短線反彈視為誘多假動作，不追）", {"日": True}, False),
])
def test_check_long_trial_flag(monkeypatch, final, trial_by_tf, expected):
    monkeypatch.setattr(notify_email, "full_check", lambda *a, **k: {
        "最終建議": final, "收盤": 100.0, "資料日期": "2026-12-28",
        "各週期明細": {tf: {"試單": t} for tf, t in trial_by_tf.items()},
    })

    *_rest, trial, _key_event, err = notify_email._check_long("2330", "TW", "", "")

    assert err is None
    assert trial is expected


# ------------------------------------------------------------------
# 整條 main()：信件內容與存檔
# ------------------------------------------------------------------
def _run_main(monkeypatch, tmp_path, new, trial=False, prev="觀望", prev_trial=False,
              prev_date="2026-12-24", prev_close="100.0", close=100.0, first_run=False,
              watchlist=(("台積電", "2330", "TW", "固定"),), log_exists=True):
    """只換掉外部依賴（API／寄信／檔案路徑），main() 本身照跑。"""
    monkeypatch.setenv("GMAIL_ADDRESS", "test@example.com")
    monkeypatch.setenv("GMAIL_APP_PASSWORD", "dummy")
    state_file = tmp_path / "last_signals.json"
    log_file = tmp_path / "signal_log.csv"
    changes_file = tmp_path / "signal_changes.csv"
    if not first_run:
        entry = {"名稱": "台積電", "代碼": "2330", "長期": prev, "來源": "固定", "大戶": None}
        if prev_trial is not None:   # None＝加這個欄位之前存的舊狀態
            entry["試單"] = prev_trial
        state_file.write_text(json.dumps({"2330_TW": entry}, ensure_ascii=False), encoding="utf-8")
        if log_exists:
            log_file.write_text(
                "date,name,code,market,horizon,close,signal\n"
                # 更早的一筆：同價不同日，確認比的是「上一筆」不是「任何一筆」
                "2026-12-20,台積電,2330,TW,長期,100.0,買進\n"
                f"{prev_date},台積電,2330,TW,長期,{prev_close},{prev}\n"
                "2026-12-24,別檔,9999,TW,長期,100.0,觀望\n", encoding="utf-8")
    monkeypatch.setattr(notify_email, "STATE_FILE", state_file)
    monkeypatch.setattr(notify_email, "SIGNAL_LOG_FILE", log_file)
    monkeypatch.setattr(notify_email, "SIGNAL_CHANGES_FILE", changes_file)
    monkeypatch.setattr(notify_email, "full_watchlist", lambda: list(watchlist))
    monkeypatch.setattr(
        notify_email, "_check_long",
        lambda code, *a: ((new, close, "2026-12-24", False, [], trial, None, None) if code == "2330"
                          else ("觀望", 50.0, "2026-12-24", False, [], False, None, None)))
    monkeypatch.setattr(notify_email, "_check_holding", lambda *a: None)
    monkeypatch.setattr(notify_email, "_check_contract_liability", lambda *a: None)
    monkeypatch.setattr(notify_email, "_load_my_holdings", lambda: {})
    monkeypatch.setattr(notify_email.ir, "archive_tpex_snapshot", lambda d: "")
    monkeypatch.setattr(notify_email.iar, "flush", lambda: {})
    monkeypatch.setattr(notify_email.src_conflicts, "append_conflicts", lambda rows: 0)
    sent = []
    monkeypatch.setattr(notify_email, "send_email",
                        lambda subject, plain, html, addr, pwd: sent.append((plain, html)))

    notify_email.main()

    assert len(sent) == 1, "沒有寄信"
    return sent[0], state_file, log_file, changes_file


@pytest.mark.parametrize("first_run", [False, True])
def test_trial_buy_shows_size_and_three_exits(monkeypatch, tmp_path, first_run):
    bodies, *_ = _run_main(monkeypatch, tmp_path, "買進", trial=True, first_run=first_run)

    for body in bodies:
        assert "買進（試單 5%）" in body
        for keyword in EXIT_KEYWORDS:
            assert keyword in body


def test_trial_size_is_read_from_rules(monkeypatch, tmp_path):
    monkeypatch.setitem(sd.RULES["entry_rules"]["sizing"]["trial_pct"], "value", 0.08)

    bodies, *_ = _run_main(monkeypatch, tmp_path, "買進", trial=True)

    for body in bodies:
        assert "買進（試單 8%）" in body


@pytest.mark.parametrize("first_run", [False, True])
def test_normal_buy_has_no_trial_text(monkeypatch, tmp_path, first_run):
    bodies, *_ = _run_main(monkeypatch, tmp_path, "買進", first_run=first_run)

    for body in bodies:
        assert "買進" in body
        assert "試單" not in body
        assert "平台過不去" not in body


def test_previous_trial_is_labelled_but_exits_are_not_repeated(monkeypatch, tmp_path):
    """上次是試單、這次轉觀望：左邊也不能寫成單純的「買進」。"""
    bodies, *_ = _run_main(monkeypatch, tmp_path, "觀望", prev="買進", prev_trial=True)

    for body in bodies:
        assert "買進（試單 5%）" in body
        assert "平台過不去" not in body


def test_industry_group_hint_uses_trial_label(monkeypatch, tmp_path):
    monkeypatch.setitem(sd.RULES, "industry_groups", {"測試族群": ["2330", "2303"]})

    bodies, *_ = _run_main(
        monkeypatch, tmp_path, "買進", trial=True,
        watchlist=(("台積電", "2330", "TW", "固定"), ("聯電", "2303", "TW", "固定")))

    for body in bodies:
        assert "觸發買進（試單 5%）" in body


def test_saved_classifications_stay_plain(monkeypatch, tmp_path):
    """顯示標籤不可以滲進存檔的分類，否則回測與下次比對都會壞掉。"""
    _, state_file, log_file, changes_file = _run_main(
        monkeypatch, tmp_path, "買進", trial=True, close=101.0)

    log = [r for r in csv.DictReader(log_file.open(encoding="utf-8")) if r["code"] == "2330"]
    changes = list(csv.DictReader(changes_file.open(encoding="utf-8")))
    state = json.loads(state_file.read_text(encoding="utf-8"))["2330_TW"]
    assert list(log[-1]) == ["date", "name", "code", "market", "horizon", "close", "signal"]
    assert log[-1]["signal"] == "買進"
    assert (changes[0]["prev_signal"], changes[0]["new_signal"]) == ("觀望", "買進")
    assert (state["長期"], state["試單"]) == ("買進", True)


# ------------------------------------------------------------------
# 規則更新造成的異動
# ------------------------------------------------------------------
def test_same_date_and_close_is_marked_as_rule_change(monkeypatch, tmp_path):
    bodies, *_ = _run_main(monkeypatch, tmp_path, "買進")

    for body in bodies:
        assert RULE_NOTE in body


@pytest.mark.parametrize("over", [
    {"prev_date": "2026-12-23"},      # 換了一根日K、剛好平盤
    {"prev_close": "99.5"},           # 同一天但收盤價不同
    {"close": None, "prev_close": ""},  # 沒有收盤價可比，不能當成相同
    {"log_exists": False},            # 沒有上一筆可比
])
def test_market_change_is_not_marked(monkeypatch, tmp_path, over):
    bodies, *_ = _run_main(monkeypatch, tmp_path, "買進", **over)

    for body in bodies:
        assert RULE_NOTE not in body


# ------------------------------------------------------------------
# 試單 → 波段買進：分類都是「買進」，但意義不同，要寄信
# ------------------------------------------------------------------
def test_trial_upgraded_to_normal_buy_sends_mail(monkeypatch, tmp_path):
    bodies, state_file, _, changes_file = _run_main(
        monkeypatch, tmp_path, "買進", prev="買進", prev_trial=True, close=105.0)

    plain, html = bodies
    assert "買進（試單 5%） → 買進" in plain
    assert "買進（試單 5%）" in html
    for body in bodies:
        assert "試單轉為波段買進" in body
        assert "平台過不去" not in body
    assert json.loads(state_file.read_text(encoding="utf-8"))["2330_TW"]["試單"] is False
    # 分類沒變，事件紀錄不可以多出一筆「買進→買進」
    assert not changes_file.exists()


@pytest.mark.parametrize("prev_trial, trial", [(True, True), (False, False)])
def test_unchanged_buy_sends_nothing(monkeypatch, tmp_path, prev_trial, trial):
    with pytest.raises(AssertionError, match="沒有寄信"):
        _run_main(monkeypatch, tmp_path, "買進", prev="買進",
                  prev_trial=prev_trial, trial=trial)


def test_normal_buy_weakened_to_trial_sends_mail(monkeypatch, tmp_path):
    """股價跌到下彎的生死線之下才會變試單，對波段部位是轉弱，不能寫成轉強。"""
    monkeypatch.setitem(sd.RULES, "industry_groups", {"測試族群": ["2330", "2303"]})

    bodies, _, _, changes_file = _run_main(
        monkeypatch, tmp_path, "買進", prev="買進", trial=True, close=95.0,
        watchlist=(("台積電", "2330", "TW", "固定"), ("聯電", "2303", "TW", "固定")))

    assert "買進 → 買進（試單 5%）" in bodies[0]
    for body in bodies:
        assert "波段買進轉弱為試單" in body
        assert "1檔轉弱（台積電）" in body
        assert "轉強" not in body
        assert "平台過不去" in body
        assert "同族群" not in body   # 轉弱不是買進觸發，不提示族群聯動
    assert not changes_file.exists()


def test_old_state_without_trial_field_is_not_a_change(monkeypatch, tmp_path):
    with pytest.raises(AssertionError, match="沒有寄信"):
        _run_main(monkeypatch, tmp_path, "買進", prev="買進", prev_trial=None, trial=True)

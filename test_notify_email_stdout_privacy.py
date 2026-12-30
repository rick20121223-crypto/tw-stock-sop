"""
notify_email.py 的 stdout 不可以含個人持股資料。

2026-12-27：原本 main() 直接 `print(plain)` 把整封信印出來，而信裡的
🛑停損提醒區塊帶有 data/my_holdings.csv 來的均價、現價、虧損%。
GitHub Actions 的 run log 對這個公開 repo 的任何人都看得到，等於把
「哪幾檔、成本多少、現在虧多少」公開。信本身是寄給使用者自己的，
內容照舊；只有 stdout 要收斂成「已寄信 + 各區塊筆數」。

兩個方向都要測：stdout 不能有（本測試的重點），email 內文不能因為
修 stdout 就被一起閹掉（反向保險）。
"""

import json

import notify_email


# 停損提醒要被觸發，所以成本刻意設得比收盤價高很多（-27%，低於
# STOCK_LOSS 門檻-15%）。數字取得夠特別，才能在 stdout 裡精確搜尋。
_AVG_COST = 1234.5
_CLOSE = 900.0
_SHARES = 5000


def _setup(monkeypatch, tmp_path):
    """把 main() 會碰到的外部依賴全部換掉：不打任何 API、不碰 repo 裡的
    真實狀態檔、不真的寄信。回傳一個 list，send_email() 的呼叫參數會被
    記進去，讓測試可以檢查「信裡到底寄了什麼」。"""
    monkeypatch.setenv("GMAIL_ADDRESS", "test@example.com")
    monkeypatch.setenv("GMAIL_APP_PASSWORD", "dummy")
    monkeypatch.setenv("FINMIND_TOKEN", "")
    monkeypatch.setenv("FUGLE_API_KEY", "dummy")

    state_file = tmp_path / "last_signals.json"
    state_file.write_text(json.dumps({
        "2330_TW": {"名稱": "台積電", "代碼": "2330", "長期": "觀望",
                     "來源": "固定", "大戶": None},
    }, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(notify_email, "STATE_FILE", state_file)
    monkeypatch.setattr(notify_email, "SIGNAL_LOG_FILE", tmp_path / "signal_log.csv")
    monkeypatch.setattr(notify_email, "SIGNAL_CHANGES_FILE", tmp_path / "signal_changes.csv")

    monkeypatch.setattr(notify_email, "full_watchlist",
                        lambda: [("台積電", "2330", "TW", "固定")])
    # 「觀望」→「賣出減碼」：製造一筆長期異動，讓 main() 真的走到寄信那段
    monkeypatch.setattr(notify_email, "_check_long",
                        lambda code, market, token, key: (
                            "賣出減碼", _CLOSE, "2026-12-26", None, [], False, None, None))
    monkeypatch.setattr(notify_email, "_check_holding", lambda code, market: None)
    monkeypatch.setattr(notify_email, "_check_contract_liability",
                        lambda code, market, token, check_today: None)
    monkeypatch.setattr(notify_email, "_load_my_holdings", lambda: {
        "2330": {"name": "台積電", "avg_cost": _AVG_COST, "shares": _SHARES},
    })

    monkeypatch.setattr(notify_email.ir, "archive_tpex_snapshot", lambda d: "")
    monkeypatch.setattr(notify_email.iar, "flush", lambda: {})
    monkeypatch.setattr(notify_email.src_conflicts, "append_conflicts", lambda rows: 0)

    sent = []
    monkeypatch.setattr(notify_email, "send_email",
                        lambda subject, plain, html, addr, pwd: sent.append(
                            {"subject": subject, "plain": plain, "html": html}))
    return sent


def test_stdout_has_no_avg_cost(monkeypatch, tmp_path, capsys):
    sent = _setup(monkeypatch, tmp_path)

    notify_email.main()

    assert len(sent) == 1, f"預期寄出1封信，實際{len(sent)}封"
    out = capsys.readouterr().out

    for forbidden in ["均價", "現價", f"{_AVG_COST:.2f}", str(_AVG_COST),
                       f"{_CLOSE:.2f}", str(_SHARES)]:
        assert forbidden not in out, (
            f"stdout 不該出現個人持股資料 {forbidden!r}，實際輸出：\n{out}"
        )
    # -27.1%：虧損幅度本身也是個人資料，不能靠「沒印均價」就算過關
    assert "27.1" not in out, f"stdout 不該出現虧損幅度，實際輸出：\n{out}"
    assert "已寄信" in out, f"stdout 仍應回報有寄信，實際輸出：\n{out}"


def test_email_body_still_has_avg_cost(monkeypatch, tmp_path):
    """反向保險：信是寄給使用者自己的，停損提醒的均價/現價照舊要在信裡，
    不可以為了修 stdout 把 email 內容一起拿掉。"""
    sent = _setup(monkeypatch, tmp_path)

    notify_email.main()

    plain = sent[0]["plain"]
    assert f"均價{_AVG_COST:.2f}" in plain, f"信件純文字應保留均價，實際：\n{plain}"
    assert f"現價{_CLOSE:.2f}" in plain, f"信件純文字應保留現價，實際：\n{plain}"
    assert f"均價{_AVG_COST:.2f}" in sent[0]["html"], "信件HTML應保留均價"

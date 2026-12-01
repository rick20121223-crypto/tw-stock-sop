"""
signal_changes.csv 的 timestamp 必須是台灣時間（帶 +08:00 時區）。

2026-12-01 診斷「信的結論跟 chat 不一致」時發現：append_signal_changes()
用裸的 datetime.now()，在 GitHub Actions runner 上寫出的是 UTC 時間，跟
同一份檔案 date 欄位、以及全檔其他地方堅持用 tw_time.taiwan_today() 的
台灣時區認知差 8 小時，反推「某筆變化是哪個瞬間算出來的」時會誤判。
"""
from datetime import datetime, timedelta

import notify_email


def test_signal_changes_timestamp_is_taiwan_time(tmp_path, monkeypatch):
    out = tmp_path / "signal_changes.csv"
    monkeypatch.setattr(notify_email, "SIGNAL_CHANGES_FILE", out)

    notify_email.append_signal_changes(
        [{"name": "測試", "code": "9999", "prev": "觀望", "new": "買進", "close": 100.0}],
        "長期",
    )

    rows = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 2, f"預期表頭+1筆，實際：{rows}"
    stamp = rows[1].split(",")[0]

    parsed = datetime.fromisoformat(stamp)
    assert parsed.utcoffset() == timedelta(hours=8), (
        f"timestamp 應帶台灣時區 +08:00，實際拿到 {stamp!r}"
        f"（utcoffset={parsed.utcoffset()}）"
    )

"""
規則衝突紀錄：「價格守住平台」vs「均線斜率向下、加碼被否決」的案例累積。

用途是蒐集實際案例去問但丁老師「平台優先」跟「均線裁決權」哪個優先——
目前程式的行為是均線否決加碼（既有的 ma_step.key_down_penalty 與
watch_rules.bear_regime_fake_rally_guard），照老師說明不動，這份紀錄
**不影響任何判讀結論**，純粹是事後分析用的證據。

儲存方式沿用 notify_email.append_signal_changes() 那一套，不是紙上交易
帳本（ledger_store）那一套，原因：
  - 這是判讀層的事件式診斷輸出，跟 data/signal_changes.csv 同一類，不是
    有金額、要算績效、有PIN鎖的交易紀錄。
  - data/ 下的CSV由 GitHub Actions 跑完直接commit進repo（見 notify.yml），
    已經在穩定運作；ledger_store的CSV後端在Streamlit Cloud重啟就清空，
    要持久得走Google Sheets，為一份「問過老師就會作廢」的清單去改
    LedgerStore抽象類別+兩個實作+兩份測試不划算。
之後若想在Google Sheets上看，這份CSV可以直接匯入成一個分頁。

同一天同一檔同一週期只記一筆（見 append_conflicts 的去重）：notify.yml
有三個備援cron、同一個交易日會跑好幾次，不去重的話會像 signal_log.csv
當初那樣累積出大量同日重複列（見 multi_timeframe_check.full_check 註解
提到的587次同日衝突）。
"""

import csv
from pathlib import Path
from typing import Dict, List

CONFLICTS_FILE = Path(__file__).parent / "data" / "sop_rule_conflicts.csv"

FIELDS = [
    "data_date",             # 日線最後一根K棒的交易日（不是執行當下的系統日期）
    "code",
    "name",
    "timeframe",
    "close",
    "platform_held_level",   # Step6：收盤貼著左側平台支撐之上、未破的那個價位
    "platform_held_source",  # 該支撐的來源標籤（整理平台／前低／頸線…）
    "second_leg_level",      # 平台/前低打出兩次腳、底部未實質跌破的價位
    "ma_col",                # 生死線欄名（日/週MA35、60分MA240、5分MA300）
    "ma_slope",              # 該均線斜率（記錄用，觸發條件就是「下彎」）
    "conclusion",            # 當下的最終結論（加碼被否決後的結果）
    "ma_bias",
    "score",
    "strong_bullish",        # add_rules四項門檻是否其實都過了
    "bear_guard_triggered",  # 是否由 bear_regime_fake_rally_guard 降級
]


def _existing_keys() -> set:
    """已經記過的 (data_date, code, timeframe)。"""
    if not CONFLICTS_FILE.exists():
        return set()
    with open(CONFLICTS_FILE, "r", newline="", encoding="utf-8") as f:
        return {
            (row.get("data_date", ""), row.get("code", ""), row.get("timeframe", ""))
            for row in csv.DictReader(f)
        }


def append_conflicts(rows: List[Dict]) -> int:
    """append 尚未記過的衝突案例，回傳實際寫入筆數。

    rows 的每個元素是 sop_decision.Verdict.ma_add_conflict 的內容，再補上
    data_date / code / name 三個欄位（判讀層不知道自己在看哪一檔）。
    """
    if not rows:
        return 0

    seen = _existing_keys()
    new_rows = []
    for row in rows:
        key = (str(row.get("data_date", "")), str(row.get("code", "")),
               str(row.get("timeframe", "")))
        if key in seen:
            continue
        seen.add(key)
        new_rows.append(row)
    if not new_rows:
        return 0

    CONFLICTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    file_exists = CONFLICTS_FILE.exists()
    with open(CONFLICTS_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        for row in new_rows:
            writer.writerow(row)
    return len(new_rows)

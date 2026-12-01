"""把每天排程已經抓到的 60分/5分 分K存檔，累積出能回測「短線否決層」的歷史。

為什麼需要這個：長期判讀自 2026-10-20 起多了一層「60分/5分有沒有同步」的
否決（見 notify_email.py 開頭說明與 sop_decision.
_combine_timeframes_day_60m_primary）——日線偏多但任一短週期轉弱時，結論
會變成「長線續抱、短線先出場」，classify_final 歸類為觀望。而
historical_backtest.py 只回放週+日、沒有這層，實測買進發生率因此高估約
7.8 倍（回放 6.86 筆/檔/年 vs 線上 0.88 筆/檔/年），所以現有回放不能代表
線上系統的實際表現。

Fugle 不保留足夠久的分K歷史（historical_backtest.py 開頭已說明免費方案拿
不到夠久的分K），這層只能靠「從現在開始每天存」慢慢累積。存檔用的是排程
本來就為了判讀而抓的 DataFrame（full_check(include_dataframes=True)），
不另外打 API、不多花 Fugle 額度。

檔案結構：data/intraday_60/<交易日>.csv、data/intraday_5/<交易日>.csv，
一個交易日一個檔，裡面含當天所有觀察清單股票的K棒。只存原始OHLCV，不存
算過的指標欄位——回測時重算指標即可，存了只是讓檔案變大、而且指標邏輯
一改這些欄位就過期。

刻意「同一個交易日只寫一次、已存在就跳過」：
- 盤後的分K不會再變，重寫只會讓 git 每天重新存一份整檔
- 第一次執行時 get_intraday_data 的預設 lookback（60分 120 天、5分 20 天）
  會一次帶回好幾個月的歷史，依交易日拆開寫出去就等於自動回填，不必另外
  寫回填腳本
"""

import threading
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"

# 只留原始K棒欄位（date 是分K的時間戳，不是交易日）。code 由本模組補上，
# 因為一個檔案裡混了整份觀察清單的股票。
BAR_COLUMNS = ["date", "open", "max", "min", "close", "volume"]

# notify_email.py 用 ThreadPoolExecutor 同時跑好幾檔，collect() 會被多個
# 執行緒呼叫，所以緩衝區要上鎖。寫檔集中在最後的 flush() 一次做完，不在
# 各執行緒裡各自開檔案，避免同一個交易日的檔案被並行讀寫。
_lock = threading.Lock()
_buffer = []  # [(timeframe, DataFrame), ...]
# 已經警告過的「週期 + 缺哪些欄位」組合，同一種問題只印一次，不要整份
# 清單每檔都印一行
_warned = set()


def archive_dir(timeframe: str) -> Path:
    """timeframe 傳 full_check 的週期名（"60分"/"5分"）或純數字（"60"/"5"）
    都可以，一律正規化成 data/intraday_<數字>/。"""
    return DATA_DIR / f"intraday_{timeframe.replace('分', '')}"


def collect(df: pd.DataFrame, timeframe: str, code: str) -> None:
    """把一檔股票的分K放進緩衝區，等 flush() 一起寫出。抓取失敗/空資料
    直接略過——存檔是附帶的副產品，不該影響當次判讀與通知。"""
    if df is None or df.empty:
        return
    missing = [c for c in BAR_COLUMNS if c not in df.columns]
    if missing:
        # 刻意印出來、不要靜默跳過：BAR_COLUMNS 是照 stock_core.
        # get_intraday_data() 目前的回傳欄位寫死的，哪天 Fugle 改欄位名稱
        # （或 SDK 換版）就會整批存不進去。靜默跳過的話要等好幾個月後發現
        # 歷史是空的才會知道，所以這裡一定要留下痕跡。
        key = (timeframe, tuple(missing))
        with _lock:
            first_time = key not in _warned
            _warned.add(key)
        if first_time:
            print(f"⚠️ 分K存檔略過：{timeframe} 缺少欄位 {missing}，"
                  f"請檢查 stock_core.get_intraday_data() 的回傳欄位是否變了")
        return
    slim = df[BAR_COLUMNS].copy()
    slim["code"] = str(code)
    with _lock:
        _buffer.append((timeframe, slim))


def flush() -> dict:
    """把緩衝區依「週期 + 交易日」拆開寫檔，回傳 {週期: 新寫入的交易日數}。

    已經存在的交易日檔案一律跳過（見模組開頭說明），所以這個函式可以重複
    呼叫、也不怕備援排程同一天跑好幾次。
    """
    with _lock:
        pending = list(_buffer)
        _buffer.clear()

    written = {}
    by_tf = {}
    for timeframe, df in pending:
        by_tf.setdefault(timeframe, []).append(df)

    for timeframe, frames in by_tf.items():
        out_dir = archive_dir(timeframe)
        out_dir.mkdir(parents=True, exist_ok=True)
        merged = pd.concat(frames, ignore_index=True)
        # 分K的 date 是時間戳（如 2026-12-01 09:00:00），前10碼就是交易日
        merged["_trading_day"] = merged["date"].astype(str).str[:10]

        count = 0
        for day, group in merged.groupby("_trading_day"):
            target = out_dir / f"{day}.csv"
            if target.exists():
                continue
            group.drop(columns=["_trading_day"]).sort_values(
                ["code", "date"]
            ).to_csv(target, index=False, encoding="utf-8")
            count += 1
        written[timeframe] = count

    return written

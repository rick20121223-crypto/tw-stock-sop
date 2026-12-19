"""把每天排程已經抓到的 60分/5分 分K存檔，累積出能回測「短線否決層」的歷史。

為什麼需要這個：長期判讀自 2026-10-20 起多了一層「60分/5分有沒有同步」的
否決（見 notify_email.py 開頭說明與 sop_decision.
_combine_timeframes_day_60m_primary）——日線偏多但任一短週期轉弱時，結論
會變成「長線續抱、短線先出場」，classify_final 歸類為觀望。而
historical_backtest.py 只回放週+日、沒有這層，實測買進發生率因此高估約
7.8 倍（回放 6.86 筆/檔/年 vs 線上 0.88 筆/檔/年），所以現有回放不能代表
線上系統的實際表現。

Fugle 的歷史分K是「滾動視窗」：probe_fugle_intraday_depth.py 實測 60分約
350天、5分約300天內都沒有被截斷（單次請求 from~to 必須<365天是 API 的硬
限制，跟資料本身保留多久是兩回事），但再往前就拿不到，而且那個視窗會隨
時間往前滑掉。所以封存檔的價值不是「Fugle 拿不到」，是「Fugle 之後會弄
丟」——這裡是永久紀錄。歷史深度由 backfill_intraday_archive.py 一次性回填
補齊，之後靠排程每天往後累積。日常存檔用的是排程本來就為了判讀而抓的
DataFrame（full_check(include_dataframes=True)），不另外打 API、不多花
Fugle 額度。

檔案結構：data/intraday_60/<交易日>.csv.gz、data/intraday_5/<交易日>.csv.gz，
一個交易日一個檔，裡面含當天所有觀察清單股票的K棒。只存原始OHLCV，不存
算過的指標欄位——回測時重算指標即可，存了只是讓檔案變大、而且指標邏輯
一改這些欄位就過期。

為什麼壓縮：分K一天就是 60分約15KB＋5分約150KB（5分一天54根、60分5根），
一年約40MB，而這些檔案要進版控、git 會永久保留每一版 blob。實測壓縮比
5分6.0x、60分4.3x。副檔名帶 .gz 時 pandas 的 to_csv()/read_csv() 會自動
壓縮/解壓，讀寫端的程式碼完全不用改。寫出時固定 mtime=0：gzip 標頭預設
會嵌入寫檔當下的時間，不固定的話同一份資料每次寫出都是不同的位元組，
git 會看成有變動。
舊的未壓縮 .csv 仍然讀得到也仍然算「這天已經存過」（見 _existing_path），
只是不再產生新的——這是為了讓還沒跑過遷移的工作目錄不會重抓重寫。

讀取側（bars_as_of）：回測要「某一檔在某個 as_of 日期當天及以前的所有分K」。
封存是一天一個檔，逐次呼叫去開 200 多個 gz 檔會慢到不能用（回測是
檔數 x as_of天數 次呼叫），所以 load_archive() 把整個目錄讀成一份
DataFrame 並在模組層快取，bars_as_of() 只是對它做切片。快取以「週期 +
目錄路徑」為鍵（測試會改 DATA_DIR），flush() 寫出新檔後會自動失效。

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

# 新檔一律寫壓縮檔（理由見模組開頭）。讀取端/「這天存過了沒」的判斷要同時
# 認得舊的未壓縮檔，順序就是這個 tuple 的順序（新格式優先）。
ARCHIVE_SUFFIXES = (".csv.gz", ".csv")
# gzip 標頭預設嵌入寫檔時間，固定成0才能讓「同樣內容＝同樣位元組」，
# 不然每次寫出都是新的 blob。
_GZIP_OPTS = {"method": "gzip", "mtime": 0}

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


def _existing_path(timeframe: str, day: str):
    """這個交易日已經存過的檔（含舊的未壓縮 .csv），都沒有就回傳 None。"""
    out_dir = archive_dir(timeframe)
    for suffix in ARCHIVE_SUFFIXES:
        candidate = out_dir / f"{day}{suffix}"
        if candidate.exists():
            return candidate
    return None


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


# ------------------------------------------------------------------
# 讀取側：給回測用（見模組開頭「讀取側」說明）
# ------------------------------------------------------------------
# {(週期, 目錄路徑字串): DataFrame}。以目錄路徑為鍵的一部分，測試改
# DATA_DIR 時不會拿到別的目錄的快取。
_archive_cache = {}


def clear_cache() -> None:
    """清掉 load_archive() 的快取。測試換 DATA_DIR、或程式中途又寫入新檔
    時呼叫（flush() 會自己呼叫）。"""
    with _lock:
        _archive_cache.clear()


def load_archive(timeframe: str) -> pd.DataFrame:
    """把某個週期的整個封存目錄讀成一份 DataFrame（模組層快取）。

    回傳欄位＝BAR_COLUMNS + ["code", "_trading_day"]，依 (code, date) 排序。
    目錄不存在或裡面沒有檔案時回傳空 DataFrame（不是錯誤——那就是「這個
    週期還沒有任何封存」）。

    `_trading_day` 取 date 的前10碼，跟 flush() 拆檔用的是同一個約定
    （分K的 date 是帶時區的完整時間戳，例如
    2026-12-18T09:00:00.000+08:00）。刻意用字串比大小而不是轉成
    Timestamp：封存檔名本身就是交易日字串，YYYY-MM-DD 的字典序等同日期
    順序，省掉幾十萬列的時間解析。
    """
    out_dir = archive_dir(timeframe)
    cache_key = (timeframe, str(out_dir))
    with _lock:
        if cache_key in _archive_cache:
            return _archive_cache[cache_key]

    files = sorted(out_dir.glob("*.csv.gz")) + sorted(out_dir.glob("*.csv"))
    frames = [pd.read_csv(f, dtype={"code": str}) for f in files]
    if frames:
        merged = pd.concat(frames, ignore_index=True)
        merged["_trading_day"] = merged["date"].astype(str).str[:10]
        merged = merged.sort_values(["code", "date"]).reset_index(drop=True)
    else:
        merged = pd.DataFrame(columns=BAR_COLUMNS + ["code", "_trading_day"])

    with _lock:
        _archive_cache[cache_key] = merged
    return merged


def bars_as_of(timeframe: str, code: str, as_of_date: str) -> pd.DataFrame:
    """某一檔在 as_of_date（**含**當天）以前的所有分K，依時間升冪。

    這是回測「只能用當日及以前的資料」那條規則在分K這一側的落點：切片一律
    用交易日字串比較，as_of 之後的K棒不可能漏進來。回傳的是複本，呼叫端
    可以安全地往上疊指標欄位。
    """
    archive = load_archive(timeframe)
    if archive.empty:
        return archive.copy()
    as_of_day = str(as_of_date)[:10]
    mask = (archive["code"] == str(code)) & (archive["_trading_day"] <= as_of_day)
    return archive.loc[mask, BAR_COLUMNS].sort_values("date").reset_index(drop=True)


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
            if _existing_path(timeframe, day) is not None:
                continue
            target = out_dir / f"{day}{ARCHIVE_SUFFIXES[0]}"
            group.drop(columns=["_trading_day"]).sort_values(
                ["code", "date"]
            ).to_csv(target, index=False, encoding="utf-8", compression=_GZIP_OPTS)
            count += 1
        written[timeframe] = count

    # 寫出新檔之後 load_archive() 的快取就過期了（同一個行程裡先存檔再回測
    # 的話會讀到舊的）。只有真的寫了東西才清，免得每次 flush 都讓回測重讀。
    if any(written.values()):
        clear_cache()
    return written

"""一次性回填分K封存檔（data/intraday_60/、data/intraday_5/）的歷史深度。

為什麼需要這支：封存檔是從 2026-12-01 第一次執行排程時才開始累積的，當時
用的是 stock_core._INTRADAY_LOOKBACK_DAYS（60分120天、5分20天）——那組數字
是為了「算得出 MA240/MA300」而設的即時判讀用值，不是歷史深度的上限。結果
就是 60分只回溯到 2026-08、5分只回溯到 2026-11，扣掉暖身之後能跑四週期
回測的 as_of 區間短到沒有統計意義。

Fugle 實際能給多深：probe_fugle_intraday_depth.py 測過 60分約350天、5分約
300天都還沒碰到資料本身的上限（單次請求 from~to 必須<365天是 API 的硬限制，
跟資料保留多久是兩回事）。所以深度拿得到，只是當初沒去拿。

⚠️ Fugle 的歷史分K是滾動視窗，會隨時間往前滑掉——今天能回填到的最早日期，
過一年就拿不到了。所以這支「越早跑越好」，而且回填進封存檔之後就是永久
紀錄，不用再依賴 Fugle 還留著。

可以重複執行：寫檔走 intraday_archive.flush()，本來就是「同一個交易日已經
存過就跳過」的冪等設計（見該模組 docstring），所以排程斷掉幾天之後也可以
拿這支來補洞，不會動到已經存在的檔。

用法（在專案資料夾內執行，不需要參數）：
    python3 backfill_intraday_archive.py [60分lookback=350] [5分lookback=300]

FUGLE_API_KEY 取得順序：環境變數 → .streamlit/secrets.toml。刻意不吃命令列
參數，免得金鑰出現在 shell 歷史或 process list 裡。
"""

import sys
from pathlib import Path

import intraday_archive as iar
from notify_email import full_watchlist
from stock_core import get_intraday_data

# 單次請求 from~to 必須 < 365 天（Fugle 硬限制），這兩個值是
# probe_fugle_intraday_depth.py 實測「還沒碰到資料上限」的安全值。
DEFAULT_LOOKBACK = {"60": 350, "5": 300}


def _fugle_api_key() -> str:
    import os

    key = os.environ.get("FUGLE_API_KEY", "")
    if key:
        return key
    secrets_file = Path(__file__).parent / ".streamlit" / "secrets.toml"
    if secrets_file.exists():
        import toml

        return toml.loads(secrets_file.read_text(encoding="utf-8")).get("FUGLE_API_KEY", "")
    return ""


def backfill(api_key: str, lookback: dict) -> dict:
    """逐檔逐週期抓回 lookback 天的分K丟進封存緩衝區，最後一次 flush()。
    單檔失敗不中斷其他檔（回填是補歷史，缺一檔不該讓整批白跑）。

    刻意循序執行、不開 ThreadPoolExecutor：stock_core._fugle_throttle() 是
    全域節流（兩次請求間至少 1.2 秒），開再多執行緒總速率一樣被它卡住，
    平行化只會多出 429 的風險跟更難讀的錯誤輸出。
    """
    watchlist = [(name, code) for name, code, market, _src in full_watchlist() if market == "TW"]
    print(f"觀察清單共 {len(watchlist)} 檔台股，每檔抓 60分/5分兩個週期"
          f"（約 {len(watchlist) * 2} 次請求，全域節流 1.2 秒/次）\n")

    failures = {}
    for i, (name, code) in enumerate(watchlist, start=1):
        for timeframe in ("60", "5"):
            try:
                df = get_intraday_data(code, timeframe, api_key,
                                        lookback_days=lookback[timeframe])
            except Exception as exc:  # noqa: BLE001
                failures[(code, timeframe)] = str(exc)
                print(f"[{i}/{len(watchlist)}] {code} {name} {timeframe}分 ⚠️ {exc}")
                continue
            if df.empty:
                failures[(code, timeframe)] = "回傳空資料"
                print(f"[{i}/{len(watchlist)}] {code} {name} {timeframe}分 ⚠️ 回傳空資料")
                continue
            iar.collect(df, timeframe, code)
            print(f"[{i}/{len(watchlist)}] {code} {name} {timeframe}分 "
                  f"{len(df):5d}根　{str(df['date'].min())[:10]} ~ {str(df['date'].max())[:10]}")

    written = iar.flush()
    return {"written": written, "failures": failures}


def _archive_depth() -> dict:
    """回填後各週期封存了幾個交易日、最早/最晚是哪天。"""
    out = {}
    for timeframe in ("60", "5"):
        days = sorted(p.name.split(".")[0] for p in iar.archive_dir(timeframe).glob("*.csv*"))
        out[timeframe] = (len(days), days[0] if days else None, days[-1] if days else None)
    return out


if __name__ == "__main__":
    api_key = _fugle_api_key()
    if not api_key:
        print("找不到 FUGLE_API_KEY（環境變數與 .streamlit/secrets.toml 都沒有），無法回填。")
        sys.exit(1)

    lookback = dict(DEFAULT_LOOKBACK)
    if len(sys.argv) > 1:
        lookback["60"] = int(sys.argv[1])
    if len(sys.argv) > 2:
        lookback["5"] = int(sys.argv[2])

    before = _archive_depth()
    result = backfill(api_key, lookback)
    after = _archive_depth()

    print("\n=== 新寫入的交易日數 ===")
    for timeframe, count in sorted(result["written"].items()):
        print(f"  {timeframe}分：{count} 天")

    print("\n=== 封存深度（回填前 -> 回填後）===")
    for timeframe in ("60", "5"):
        b, a = before[timeframe], after[timeframe]
        print(f"  {timeframe}分：{b[0]} 天（{b[1]} ~ {b[2]}）"
              f" -> {a[0]} 天（{a[1]} ~ {a[2]}）")

    if result["failures"]:
        print(f"\n=== 失敗 {len(result['failures'])} 筆（不影響其他檔）===")
        for (code, timeframe), err in result["failures"].items():
            print(f"  {code} {timeframe}分：{err}")

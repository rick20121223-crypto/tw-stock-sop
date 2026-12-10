"""
回測 2026-12-10 新增的兩條多方鏡像規則：
  intraday_open_recovery  盤中跌破當日開盤價後站回之上（這裡測5分）
  mtm_low_golden_cross    60分MTM在零軸之下剛黃金交叉自己的均線

兩條合在一支：它們共用同一組取資料與forward-return機制，而且是同一件事的
兩半（試單要用的多方訊號）。條件直接用 production 依賴的同一組欄位，不自己
再寫一套定義。

⭐ 這支同時是一個**方法論檢驗**：2026-12-10 三次回測都踩到同一個坑——把轉折
概念操作化成「處在某個位置」，就會變成高頻狀態、鑑別力被稀釋
（mtm.cross_mode 的雙線佔50%K棒、min5_intraday_open_break 的③佔1/3K棒）。
這兩條一開始就用「事件」（曾跌破後站回／剛交叉）。如果事件版的筆數明顯更
少、而偏多的幅度明顯更大，那就驗證了那個教訓；如果沒有，那就是「事件 vs
狀態」不是真正的問題所在，得另找原因。

讀法：這兩條是**偏多**訊號，所以要看觸發後報酬比baseline更**好**、下跌比例
更低。對照組刻意放「處在開盤價之上」（狀態版）跟「維持在藍線之上」（狀態版），
直接比事件版與狀態版的差別。

用法（需要FUGLE_API_KEY）：
    python3 test_bullish_mirror_signals_backtest.py <FUGLE_API_KEY> [5分lookback=20] [60分lookback=350]
"""
import concurrent.futures
import sys

import pandas as pd

from stock_core import STOCK_NAME_MAP, get_intraday_data, run_all_indicators, unique_watchlist

FWD_5M = (6, 12, 24)      # 5分K：約30分/1小時/2小時
FWD_60M = (5, 10, 20)     # 60分K


def _fwd(df: pd.DataFrame, idx: int, windows) -> dict:
    base = float(df.loc[idx, "close"])
    max_idx = df.index.max()
    return {n: (float(df.loc[idx + n, "close"]) / base - 1 if idx + n <= max_idx else None)
            for n in windows}


def _one_5m(name: str, code: str, key: str, lookback: int) -> tuple:
    try:
        df = get_intraday_data(code, "5", key, lookback_days=lookback)
        if df.empty or len(df) < 320:
            return code, None, "5分資料不足"
        df = run_all_indicators(df, "5分").reset_index(drop=True)
        if "當日開盤" not in df.columns or "當日最低" not in df.columns:
            return code, None, "缺當日開盤/當日最低欄位"
        rows = []
        for idx in df.index:
            day_open, day_low, close = (df.loc[idx, "當日開盤"], df.loc[idx, "當日最低"],
                                         df.loc[idx, "close"])
            if any(pd.isna(v) for v in (day_open, day_low, close)):
                continue
            row = {"name": name, "code": code,
                   # 事件版（production 的條件）：曾跌破後站回
                   "recovery": bool(day_low < day_open and close >= day_open),
                   # 狀態版（對照）：單純處在開盤價之上，不管有沒有跌破過
                   "above_open": bool(close >= day_open)}
            for n, v in _fwd(df, idx, FWD_5M).items():
                row[f"fwd_{n}"] = v
            rows.append(row)
        return code, pd.DataFrame(rows), None
    except Exception as exc:  # noqa: BLE001
        return code, None, str(exc)


def _one_60m(name: str, code: str, key: str, lookback: int) -> tuple:
    try:
        df = get_intraday_data(code, "60", key, lookback_days=lookback)
        if df.empty or len(df) < 40:
            return code, None, "60分資料不足"
        df = run_all_indicators(df, "60分").reset_index(drop=True)
        if "MTM_MA" not in df.columns:
            return code, None, "缺MTM_MA欄位"
        above = df["MTM"] >= df["MTM_MA"]
        just_crossed = above & ~above.shift(1, fill_value=False)
        rows = []
        for idx in df.index:
            if pd.isna(df.loc[idx, "MTM"]) or pd.isna(df.loc[idx, "MTM_MA"]):
                continue
            below_zero = bool(df.loc[idx, "MTM"] < 0)
            row = {"name": name, "code": code,
                   # 事件版（production 的條件）：剛交叉，且在零軸之下
                   "cross_low": bool(just_crossed.loc[idx] and below_zero),
                   # 事件版但不要求零軸之下（對照 require_below_zero 的必要性）
                   "cross_any": bool(just_crossed.loc[idx]),
                   # 狀態版（對照）：維持在藍線之上
                   "above_ma": bool(above.loc[idx])}
            for n, v in _fwd(df, idx, FWD_60M).items():
                row[f"fwd_{n}"] = v
            rows.append(row)
        return code, pd.DataFrame(rows), None
    except Exception as exc:  # noqa: BLE001
        return code, None, str(exc)


def _collect(fn, key, lookback):
    watchlist = [(n, c) for n, c, m in unique_watchlist(STOCK_NAME_MAP) if m == "TW"]
    frames, errors = [], {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(fn, n, c, key, lookback) for n, c in watchlist]
        for future in concurrent.futures.as_completed(futures):
            code, df, err = future.result()
            if err:
                errors[code] = err
            elif df is not None and not df.empty:
                frames.append(df)
    for code, err in errors.items():
        print(f"⚠️ {code}：{err}")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _print(label: str, group: pd.DataFrame, windows) -> None:
    if group.empty:
        print(f"{label}：0筆")
        return
    parts = []
    for n in windows:
        valid = group[f"fwd_{n}"].dropna()
        parts.append(f"{n}根 {round(valid.mean() * 100, 3)}%／跌{round((valid < 0).mean() * 100, 1)}%"
                     if len(valid) else f"{n}根 無資料")
    print(f"{label}：{len(group)}筆（{group['code'].nunique()}檔）")
    print("  " + "　".join(parts))


if __name__ == "__main__":
    key = sys.argv[1] if len(sys.argv) > 1 else ""
    lb5 = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    lb60 = int(sys.argv[3]) if len(sys.argv) > 3 else 350
    if not key:
        print("需要Fugle API Key才能跑這個回測（分K歷史資料）。")
        sys.exit(1)

    print("=== intraday_open_recovery（5分）：事件版 vs 狀態版 ===")
    d5 = _collect(_one_5m, key, lb5)
    if not d5.empty:
        print(f"（{lb5}天、{d5['code'].nunique()}檔、{len(d5)}根5分K）\n")
        _print("baseline（全部K棒）", d5, FWD_5M)
        print()
        _print("★事件版：曾跌破當日開盤後站回（production）", d5[d5["recovery"]], FWD_5M)
        print()
        _print("　對照 狀態版：單純收在當日開盤之上", d5[d5["above_open"]], FWD_5M)
    print()

    print("=== mtm_low_golden_cross（60分）：事件版 vs 狀態版 ===")
    d60 = _collect(_one_60m, key, lb60)
    if not d60.empty:
        print(f"（{lb60}天、{d60['code'].nunique()}檔、{len(d60)}根60分K）\n")
        _print("baseline（全部K棒）", d60, FWD_60M)
        print()
        _print("★事件版：零軸之下剛黃金交叉（production）", d60[d60["cross_low"]], FWD_60M)
        print()
        _print("　對照 剛交叉但不限零軸之下", d60[d60["cross_any"]], FWD_60M)
        print()
        _print("　對照 狀態版：維持在藍線之上", d60[d60["above_ma"]], FWD_60M)
    print()
    print("讀法：這兩條是偏多訊號，要看觸發後報酬比baseline更**好**、下跌比例")
    print("更低。重點是事件版 vs 狀態版的對比——如果事件版筆數少很多、偏多幅度")
    print("明顯更大，就驗證了2026-12-10那個教訓（轉折要用事件、不要用狀態）；")
    print("如果沒有差，那「事件vs狀態」就不是真正的問題所在，要另找原因。")

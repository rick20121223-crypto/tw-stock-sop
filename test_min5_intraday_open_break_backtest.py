"""
回測「5分收破當日開盤價＋同時跌破20MA」(min5_intraday_open_break) 的實際
預測力。

老師那句話有一個**可以直接驗證**的預測：「只要四關價破了、且5分20MA也守
不住，就可以提前預判價格會往下找240~300MA」。所以除了常見的forward return
之外，這支特別量一件事：觸發之後，價格**有沒有真的去碰到240~300MA區間**
（往下觸及MA240或MA300）。那是老師原話的直接檢驗。

條件直接呼叫 production 的 _step2_min5_intraday_open_break 所依賴的同一組
欄位（當日開盤／close／MA20），不自己再寫一套定義。

對照組刻意分三組，用來檢驗老師那個「且」有沒有必要：
  ①只破當日開盤（20MA仍守住）
  ②只跌破20MA（當日開盤仍守住）
  ③兩者同時（production 會示警的那組）
如果③沒有比①②更明顯偏空，那個「且」就只是讓訊號變少、沒有變準。

用法（需要FUGLE_API_KEY）：
    python3 test_min5_intraday_open_break_backtest.py <FUGLE_API_KEY> [lookback天數=20]
"""
import concurrent.futures
import sys

import pandas as pd

from stock_core import STOCK_NAME_MAP, get_intraday_data, run_all_indicators, unique_watchlist

BAR_FORWARD_WINDOWS = (6, 12, 24)   # 5分K：約30分鐘／1小時／2小時
ZONE_LOOKAHEAD_BARS = 24            # 檢查「有沒有去碰240~300MA」的窗口


def _analyze_one(name: str, code: str, fugle_api_key: str, lookback_days: int) -> tuple:
    try:
        df = get_intraday_data(code, "5", fugle_api_key, lookback_days=lookback_days)
        if df.empty or len(df) < 320:
            return code, None, "5分資料不足（MA300需要300根暖身）"
        df = run_all_indicators(df, "5分").reset_index(drop=True)
        for col in ("當日開盤", "MA20", "MA240", "MA300"):
            if col not in df.columns:
                return code, None, f"缺{col}欄位"

        below_open = df["close"] < df["當日開盤"]
        below_ma20 = df["close"] < df["MA20"]
        max_idx = df.index.max()

        rows = []
        for idx in df.index:
            if pd.isna(df.loc[idx, "當日開盤"]) or pd.isna(df.loc[idx, "MA20"]):
                continue
            base = float(df.loc[idx, "close"])
            row = {
                "name": name, "code": code,
                "below_open": bool(below_open.loc[idx]),
                "below_ma20": bool(below_ma20.loc[idx]),
            }
            for n in BAR_FORWARD_WINDOWS:
                nxt = idx + n
                row[f"fwd_ret_{n}b"] = float(df.loc[nxt, "close"]) / base - 1 if nxt <= max_idx else None

            # 老師原話的直接檢驗：之後有沒有真的往下觸及 240~300MA 區間
            end = min(idx + ZONE_LOOKAHEAD_BARS, max_idx)
            if end > idx:
                window = df.loc[idx + 1:end]
                zone_top = window[["MA240", "MA300"]].max(axis=1)
                row["touched_zone"] = bool((window["min"] <= zone_top).any())
            else:
                row["touched_zone"] = None
            rows.append(row)
        return code, pd.DataFrame(rows), None
    except Exception as exc:  # noqa: BLE001
        return code, None, str(exc)


def run_backtest(fugle_api_key: str, lookback_days: int) -> pd.DataFrame:
    watchlist = [(n, c) for n, c, m in unique_watchlist(STOCK_NAME_MAP) if m == "TW"]
    frames, errors = [], {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(_analyze_one, n, c, fugle_api_key, lookback_days)
                   for n, c in watchlist]
        for future in concurrent.futures.as_completed(futures):
            code, df, err = future.result()
            if err:
                errors[code] = err
            elif df is not None and not df.empty:
                frames.append(df)
    for code, err in errors.items():
        print(f"⚠️ {code}：{err}")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _print_group(label: str, group: pd.DataFrame) -> None:
    if group.empty:
        print(f"{label}：0筆")
        return
    parts = []
    for n in BAR_FORWARD_WINDOWS:
        valid = group[f"fwd_ret_{n}b"].dropna()
        parts.append(f"{n}根 {round(valid.mean() * 100, 3)}%／跌{round((valid < 0).mean() * 100, 1)}%"
                     if len(valid) else f"{n}根 無資料")
    touched = group["touched_zone"].dropna()
    zone = f"　之後{ZONE_LOOKAHEAD_BARS}根內觸及240~300MA比例 {round(touched.mean() * 100, 1)}%" \
        if len(touched) else ""
    print(f"{label}：{len(group)}筆（{group['code'].nunique()}檔）")
    print("  " + "　".join(parts) + zone)


if __name__ == "__main__":
    fugle_api_key = sys.argv[1] if len(sys.argv) > 1 else ""
    lookback_days = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    if not fugle_api_key:
        print("需要Fugle API Key才能跑這個回測（5分分K歷史資料）。")
        sys.exit(1)

    df = run_backtest(fugle_api_key, lookback_days)
    if df.empty:
        print("沒有算出任何歷史資料，無法回測。")
        sys.exit(0)

    print(f"\n回測窗口：{lookback_days}天的5分K，{df['code'].nunique()}檔，共{len(df)}根K棒\n")

    _print_group("baseline（全部K棒）", df)
    print()
    _print_group("①只破當日開盤（20MA仍守住）", df[df["below_open"] & ~df["below_ma20"]])
    print()
    _print_group("②只跌破20MA（當日開盤仍守住）", df[~df["below_open"] & df["below_ma20"]])
    print()
    _print_group("③兩者同時（production 會示警的那組）", df[df["below_open"] & df["below_ma20"]])
    print()
    print("讀法：③要比①②都更偏空，那個「且」才算有價值（否則只是讓訊號變少、")
    print("沒變準）。另外特別看「觸及240~300MA比例」——那是老師原話「可以提前")
    print("預判會往下找240~300MA」的直接檢驗，③的比例應該明顯高於baseline。")

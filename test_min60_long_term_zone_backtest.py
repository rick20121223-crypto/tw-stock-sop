"""
回測「60分MA120~MA240長線多空區間（下跌方向）」(min60_long_term_zone)
這條caveat規則的實際預測力。規則是2026-12-09依使用者對「60分生死防線
分層三條」的說明新增，目前只附加caveats提示（見 sop_decision.py
_step2_60min_long_term_zone()、sop_rules.yaml indicators.
min60_long_term_zone），還沒驗證過——這支腳本是為了決定要不要正式納入
評分。

跟 test_min60_warning_zone_backtest.py 同一套做法：60分指標在完整歷史上
算一次（run_all_indicators），直接在整條序列上用布林條件標出各組K棒，比較
之後N根K棒的報酬，跟全部K棒(baseline)對照。

讀法：這是偏空的長線示警，理想情況應該看到「區間內」那組的報酬比baseline
更差、下跌比例更高，而且「已跌破240MA」那組要比「區間內」更差——如果區間
內那組跟baseline差不多，表示「跌破120MA」這件事本身沒有獨立鑑別力，那這條
就該維持caveat-only、甚至不留。

另外對照一組「跌破MA120但MA240在MA120之上不成立」的空頭排列K棒，確認
production刻意不觸發的那些情況確實不是被漏掉的有效訊號。

用法（需要FUGLE_API_KEY）：
    python3 test_min60_long_term_zone_backtest.py <FUGLE_API_KEY> [lookback天數=350]
"""
import concurrent.futures
import sys

import pandas as pd

from stock_core import STOCK_NAME_MAP, get_intraday_data, run_all_indicators, unique_watchlist

BAR_FORWARD_WINDOWS = (5, 10, 20)


def _bar_forward_returns(df: pd.DataFrame, idx: int, windows=BAR_FORWARD_WINDOWS) -> dict:
    base = float(df.loc[idx, "close"])
    max_idx = df.index.max()
    out = {}
    for n in windows:
        future_idx = idx + n
        out[n] = float(df.loc[future_idx, "close"]) / base - 1 if future_idx <= max_idx else None
    return out


def _backtest_one(name: str, code: str, fugle_api_key: str, lookback_days: int) -> tuple:
    try:
        df = get_intraday_data(code, "60", fugle_api_key, lookback_days=lookback_days)
        if df.empty or len(df) < 250:
            return code, None, "60分資料不足（MA240需要240根暖身）"
        df = run_all_indicators(df, "60分").reset_index(drop=True)
        for col in ("MA120", "MA240"):
            if col not in df.columns:
                return code, None, f"缺{col}欄位"

        close, ma120, ma240 = df["close"], df["MA120"], df["MA240"]
        # production的觸發條件（_step2_60min_long_term_zone）
        in_zone = (close >= ma240) & (close < ma120)
        below_ma240 = close < ma240
        # 空頭排列（MA120已在MA240之下）時區間不成立，production不觸發，
        # 這裡單獨記下來對照，確認不是漏掉有效訊號。
        bear_stacked = (ma120 <= ma240) & (close < ma120)

        rows = []
        for idx in df.index:
            if pd.isna(ma120.loc[idx]) or pd.isna(ma240.loc[idx]):
                continue
            fwd = _bar_forward_returns(df, idx)
            row = {
                "name": name, "code": code,
                "in_zone": bool(in_zone.loc[idx]),
                "below_ma240": bool(below_ma240.loc[idx]),
                "bear_stacked": bool(bear_stacked.loc[idx]),
            }
            for n in BAR_FORWARD_WINDOWS:
                row[f"fwd_ret_{n}b"] = fwd[n]
            rows.append(row)
        return code, pd.DataFrame(rows), None
    except Exception as exc:  # noqa: BLE001
        return code, None, str(exc)


def run_backtest(fugle_api_key: str, lookback_days: int) -> pd.DataFrame:
    watchlist = unique_watchlist(STOCK_NAME_MAP)
    tw_watchlist = [(n, c) for n, c, m in watchlist if m == "TW"]

    all_frames, errors = [], {}
    # Fugle的頻率限制比FinMind嚴格，平行度調低，比照
    # test_min60_warning_zone_backtest.py。
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        futures = [
            executor.submit(_backtest_one, name, code, fugle_api_key, lookback_days)
            for name, code in tw_watchlist
        ]
        for future in concurrent.futures.as_completed(futures):
            code, df, err = future.result()
            if err is not None:
                errors[code] = err
            elif df is not None and not df.empty:
                all_frames.append(df)
    for code, err in errors.items():
        print(f"⚠️ {code}：{err}")
    if not all_frames:
        return pd.DataFrame()
    return pd.concat(all_frames, ignore_index=True)


def _stats(group: pd.DataFrame) -> dict:
    out = {"筆數": len(group), "股票數": group["code"].nunique()}
    for n in BAR_FORWARD_WINDOWS:
        col = f"fwd_ret_{n}b"
        valid = group[col].dropna()
        if valid.empty:
            out[f"{n}根K棒_平均報酬%"] = None
            out[f"{n}根K棒_下跌比例%"] = None
        else:
            out[f"{n}根K棒_平均報酬%"] = round(valid.mean() * 100, 3)
            out[f"{n}根K棒_下跌比例%"] = round((valid < 0).mean() * 100, 1)
    return out


def _print_group(label: str, group: pd.DataFrame) -> None:
    if group.empty:
        print(f"{label}：0筆，無法統計")
        return
    s = _stats(group)
    print(f"{label}：{s['筆數']}筆（{s['股票數']}檔股票）")
    for n in BAR_FORWARD_WINDOWS:
        print(f"  之後{n}根K棒：平均報酬 {s[f'{n}根K棒_平均報酬%']}%　"
              f"下跌比例 {s[f'{n}根K棒_下跌比例%']}%")


if __name__ == "__main__":
    fugle_api_key = sys.argv[1] if len(sys.argv) > 1 else ""
    lookback_days = int(sys.argv[2]) if len(sys.argv) > 2 else 350
    if not fugle_api_key:
        print("需要Fugle API Key才能跑這個回測（60分分K歷史資料）。")
        sys.exit(1)

    detail_df = run_backtest(fugle_api_key, lookback_days)
    if detail_df.empty:
        print("沒有算出任何歷史資料，無法回測。")
        sys.exit(0)

    print(f"回測窗口：{lookback_days}天的60分K，{detail_df['code'].nunique()}檔股票，"
          f"共{len(detail_df)}根K棒\n")

    _print_group("baseline（全部K棒）", detail_df)
    print()
    _print_group("區間內（MA240<=收盤<MA120，production會提示）",
                 detail_df[detail_df["in_zone"]])
    print()
    _print_group("已跌破MA240（production閉嘴、交給key_ma_down_veto）",
                 detail_df[detail_df["below_ma240"]])
    print()
    _print_group("空頭排列下跌破MA120（區間不成立，production不觸發）",
                 detail_df[detail_df["bear_stacked"]])
    print()
    print("讀法：區間內那組要比baseline更差（下跌比例更高）才算有鑑別力；"
          "已跌破MA240那組理論上要更差（硬否決本來就在那裡）。若區間內那組跟"
          "baseline差不多，表示『跌破120MA』沒有獨立訊息量，這條應維持"
          "caveat-only或直接拿掉。")

"""
對照 indicators.mtm.cross_mode 兩種判法的實際預測力：
  zero_axis（現狀）：MTM 穿越零軸就算翻空
  dual_line（老師的判法）：MTM 黃線向下死叉 MTM_MA 藍線才算翻空

2026-12-10發現本程式一直用零軸判法，而老師看的是雙線交叉（見 sop_rules.yaml
indicators.mtm 的落差說明）。兩者在「還在漲但漲不動」那段會給出不同答案
（test_mtm_cross_mode.py 有一條測試專門展示這個不一致），所以不能憑直覺切
——這支就是決定要不要切的依據。

MTM 只適用60分線，所以要 Fugle key。

比法跟 test_min60_warning_zone_backtest.py 同一套：60分指標在完整歷史上算
一次，直接在整條序列上用布林條件標出兩種判法各自的翻空K棒，比較之後N根K棒
的報酬，並單獨看「兩種判法不一致」的那些K棒——那才是切換會真正改掉的部分。

讀法：MTM翻空是偏空示警，理想情況是觸發後報酬比baseline更差。重點看
  (1) 哪一種判法的鑑別力更強
  (2) 「只有雙線示警」那組（零軸還沒翻負）之後是不是真的偏弱——如果是，
      代表雙線提前示警有價值；如果不是，代表那只是雜訊、現狀該保留。

用法：
    python3 test_mtm_cross_mode_compare.py <FUGLE_API_KEY> [lookback天數=350]
"""
import concurrent.futures
import sys

import pandas as pd

from stock_core import STOCK_NAME_MAP, get_intraday_data, run_all_indicators, unique_watchlist

BAR_FORWARD_WINDOWS = (5, 10, 20)


def _bar_forward_returns(df: pd.DataFrame, idx: int) -> dict:
    base = float(df.loc[idx, "close"])
    max_idx = df.index.max()
    out = {}
    for n in BAR_FORWARD_WINDOWS:
        future_idx = idx + n
        out[n] = float(df.loc[future_idx, "close"]) / base - 1 if future_idx <= max_idx else None
    return out


def _backtest_one(name: str, code: str, fugle_api_key: str, lookback_days: int) -> tuple:
    try:
        df = get_intraday_data(code, "60", fugle_api_key, lookback_days=lookback_days)
        if df.empty or len(df) < 40:
            return code, None, "60分資料不足"
        df = run_all_indicators(df, "60分").reset_index(drop=True)
        if "MTM_MA" not in df.columns:
            return code, None, "缺MTM_MA欄位"

        zero_bear = df["MTM"] < 0
        dual_bear = df["MTM"] < df["MTM_MA"]

        rows = []
        for idx in df.index:
            if pd.isna(df.loc[idx, "MTM"]) or pd.isna(df.loc[idx, "MTM_MA"]):
                continue
            fwd = _bar_forward_returns(df, idx)
            row = {"name": name, "code": code,
                   "zero_bear": bool(zero_bear.loc[idx]),
                   "dual_bear": bool(dual_bear.loc[idx])}
            for n in BAR_FORWARD_WINDOWS:
                row[f"fwd_ret_{n}b"] = fwd[n]
            rows.append(row)
        return code, pd.DataFrame(rows), None
    except Exception as exc:  # noqa: BLE001
        return code, None, str(exc)


def run_backtest(fugle_api_key: str, lookback_days: int) -> pd.DataFrame:
    watchlist = [(n, c) for n, c, m in unique_watchlist(STOCK_NAME_MAP) if m == "TW"]
    frames, errors = [], {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(_backtest_one, n, c, fugle_api_key, lookback_days)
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
    print(f"{label}：{len(group)}筆（{group['code'].nunique()}檔）")
    for n in BAR_FORWARD_WINDOWS:
        valid = group[f"fwd_ret_{n}b"].dropna()
        if valid.empty:
            print(f"  之後{n}根K棒：無資料")
            continue
        print(f"  之後{n}根K棒：平均報酬 {round(valid.mean() * 100, 3)}%　"
              f"下跌比例 {round((valid < 0).mean() * 100, 1)}%")


if __name__ == "__main__":
    fugle_api_key = sys.argv[1] if len(sys.argv) > 1 else ""
    lookback_days = int(sys.argv[2]) if len(sys.argv) > 2 else 350
    if not fugle_api_key:
        print("需要Fugle API Key才能跑這個回測（60分分K歷史資料）。")
        sys.exit(1)

    df = run_backtest(fugle_api_key, lookback_days)
    if df.empty:
        print("沒有算出任何歷史資料，無法回測。")
        sys.exit(0)

    print(f"\n回測窗口：{lookback_days}天的60分K，{df['code'].nunique()}檔，"
          f"共{len(df)}根K棒\n")

    _print_group("baseline（全部K棒）", df)
    print()
    _print_group("zero_axis 判翻空（現狀）", df[df["zero_bear"]])
    print()
    _print_group("dual_line 判翻空（老師的判法）", df[df["dual_bear"]])
    print()
    _print_group("★只有雙線示警（零軸還沒翻負）＝切換會多抓的那些",
                 df[df["dual_bear"] & ~df["zero_bear"]])
    print()
    _print_group("★只有零軸示警（雙線已回到藍線之上）＝切換會少抓的那些",
                 df[df["zero_bear"] & ~df["dual_bear"]])
    print()
    print("讀法：MTM翻空是偏空示警，理想情況是觸發後比baseline更差。")
    print("重點看「只有雙線示警」那組——那是切過去會多抓的部分，如果它之後")
    print("明顯偏弱，代表雙線提前示警有價值；如果跟baseline差不多，那只是雜訊，")
    print("現狀(zero_axis)該保留。「只有零軸示警」那組是切過去會漏掉的部分，")
    print("要確認漏掉的不是有效訊號。")

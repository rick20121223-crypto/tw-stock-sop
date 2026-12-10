"""
回測「漲停打開又跌破」(limit_up_reversal) 這條caveat規則的實際預測力。

規則2026-12-10依使用者提供的課程內容新增（見 sop_rules.yaml
indicators.limit_up_reversal、sop_decision.py _detect_limit_up_reversal），
目前只附加caveats、沒驗證過——這支腳本是為了決定要不要留、要不要調門檻。

課程說法有兩個方向，正好可以互相對照：
  ①「漲停鎖死不開」→ 老師通常當天不急著賣，留倉看隔天 → 之後應該**不差**
  ②「漲停價被打開」→ 老師說「非常不好」 → 之後應該**偏弱**
  ③ 打開又跌破今開、且上方有下彎生死線壓制（聯茂案例）→ 最差
如果數據上②③並沒有比①差，這條規則的前提就不成立。

條件直接呼叫 production 的 _detect_limit_up_reversal()，不自己再寫一套，
確保回測跟實際判讀用的是同一份條件（鎖死那組因為偵測函式會回None，另外
用同一份門檻算）。

⚠️ 漲停價是近似判定（盤中/收盤漲幅門檻，不精算tick級距），所以「漲停」
這幾組會含少量漲幅9.5%~10%但沒真的鎖到漲停的大漲日，結論要照這個定義讀。

用法（日線走FinMind免費額度，token可留空）：
    python3 test_limit_up_reversal_backtest.py [FinMind_Token] [回測月數=36] [檔數上限]
"""
import concurrent.futures
import os
import sys
from datetime import date, timedelta

import pandas as pd

import sop_decision as sd
from backtest_signal_log import FORWARD_WINDOWS, _forward_returns
from historical_backtest import WARMUP_CALENDAR_DAYS
from sop_decision import RULES
from stock_core import KEY_MA, get_stock_data, ma_slope, run_all_indicators
from test_volume_bear_confirm_ma_gate_wide import wide_watchlist

BACKTEST_MONTHS_DEFAULT = 36


def _analyze_one(name: str, code: str, market: str, api_token: str, months: int) -> tuple:
    try:
        cfg = RULES["indicators"]["limit_up_reversal"]
        intraday_th = cfg["intraday_pct"]
        locked_th = cfg["close_locked_pct"]
        slope_lookback = RULES["indicators"]["ma_slope"]["lookback"]
        key_col = KEY_MA["日"]

        today = date.today()
        start = today - timedelta(days=months * 30)
        fetch_start = (start - timedelta(days=WARMUP_CALENDAR_DAYS)).strftime("%Y-%m-%d")

        df = get_stock_data(code, market, fetch_start, str(today), api_token)
        if df.empty:
            return code, None, "日線資料為空"
        df = run_all_indicators(df, "日").sort_values("date").reset_index(drop=True)
        df["date"] = df["date"].astype(str)

        start_str = start.strftime("%Y-%m-%d")
        rows = []
        for i, as_of in enumerate(df["date"]):
            if as_of < start_str:
                continue
            latest = df.iloc[i]
            prev_close, high, close = latest.get("昨收"), latest.get("max"), latest.get("close")
            if any(pd.isna(v) for v in (prev_close, high, close)) or not prev_close:
                continue
            intraday_pct = float(high) / float(prev_close) - 1
            if intraday_pct < intraday_th:
                continue   # 盤中沒到漲停幅度，這幾組都不收

            close_pct = float(close) / float(prev_close) - 1
            locked = close_pct >= locked_th
            # production 的條件（鎖死會回None，所以鎖死那組靠上面的 locked）
            detail = sd._detect_limit_up_reversal(df.iloc[: i + 1], "日", latest)

            row = {
                "name": name, "code": code, "date": as_of, "close": float(close),
                "locked": locked,
                "opened": detail is not None,
                "broke_open": bool(detail and detail["broke_open"]),
                "key_ma_presses": bool(
                    pd.notna(latest.get(key_col))
                    and ma_slope(df.iloc[: i + 1], key_col, lookback=slope_lookback) == "下彎"
                    and float(close) < float(latest[key_col])),
            }
            fwd = _forward_returns(df, as_of)
            for n in FORWARD_WINDOWS:
                row[f"fwd_ret_{n}d"] = fwd[n]
            rows.append(row)

        # baseline 另外算：全部交易日（不只漲停日），當對照基準
        base_rows = []
        for i, as_of in enumerate(df["date"]):
            if as_of < start_str:
                continue
            fwd = _forward_returns(df, as_of)
            r = {"name": name, "code": code, "date": as_of}
            for n in FORWARD_WINDOWS:
                r[f"fwd_ret_{n}d"] = fwd[n]
            base_rows.append(r)

        return code, (pd.DataFrame(rows), pd.DataFrame(base_rows)), None
    except Exception as exc:  # noqa: BLE001
        return code, None, str(exc)


def run(api_token: str, months: int, limit: int = None) -> tuple:
    watchlist = wide_watchlist()
    if limit:
        watchlist = watchlist[:limit]
    events, baselines, errors = [], [], {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        futures = [executor.submit(_analyze_one, n, c, m, api_token, months)
                   for n, c, m in watchlist]
        for future in concurrent.futures.as_completed(futures):
            code, payload, err = future.result()
            if err:
                errors[code] = err
                continue
            ev, base = payload
            if not ev.empty:
                events.append(ev)
            if not base.empty:
                baselines.append(base)
    for code, err in errors.items():
        print(f"⚠️ {code}：{err}")
    ev_df = pd.concat(events, ignore_index=True) if events else pd.DataFrame()
    base_df = pd.concat(baselines, ignore_index=True) if baselines else pd.DataFrame()
    return ev_df, base_df


def _print_group(label: str, group: pd.DataFrame) -> None:
    if group.empty:
        print(f"{label}：0筆")
        return
    print(f"{label}：{len(group)}筆（{group['code'].nunique()}檔）")
    for n in FORWARD_WINDOWS:
        valid = group[f"fwd_ret_{n}d"].dropna()
        if valid.empty:
            print(f"  之後{n}日：無足夠資料")
            continue
        print(f"  之後{n}日：平均報酬 {round(valid.mean() * 100, 3)}%　"
              f"下跌比例 {round((valid < 0).mean() * 100, 1)}%")


if __name__ == "__main__":
    token = (sys.argv[1] if len(sys.argv) > 1 else "") or os.environ.get("FINMIND_TOKEN", "")
    months = int(sys.argv[2]) if len(sys.argv) > 2 else BACKTEST_MONTHS_DEFAULT
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else None

    ev, base = run(token, months, limit)
    if ev.empty:
        print("回測期間沒有抓到任何漲停幅度的交易日。")
        sys.exit(0)

    print(f"\n回測{months}個月，{base['code'].nunique()}檔；"
          f"盤中達漲停幅度的交易日共{len(ev)}筆\n")

    _print_group("baseline（全部交易日）", base)
    print()
    _print_group("①漲停鎖死未打開（課程：先不急著賣）", ev[ev["locked"]])
    print()
    _print_group("②漲停打開（課程：非常不好）", ev[ev["opened"]])
    print()
    _print_group("　├ 打開但收盤守住今開（第一級提示）",
                 ev[ev["opened"] & ~ev["broke_open"]])
    print()
    _print_group("　└ ③打開又跌破今開（第二級提示）",
                 ev[ev["opened"] & ev["broke_open"]])
    print()
    _print_group("　　└ 其中上方有下彎生死線壓制（聯茂案例條件）",
                 ev[ev["opened"] & ev["broke_open"] & ev["key_ma_presses"]])
    print()
    print("讀法：課程的前提是①之後不差、②偏弱、③最差。若②③沒有比①差，")
    print("或兩者都跟baseline差不多，這條規則的前提就不成立，應該拿掉或改門檻。")
    print("注意漲停是近似判定（漲幅門檻，非精算tick級距），會含少量沒真的鎖到")
    print("漲停的大漲日。")

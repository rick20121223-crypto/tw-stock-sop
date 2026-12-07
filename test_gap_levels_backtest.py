"""
回測規則3「缺口納入撐壓候選」新增的「測試壓力未過」提示（sop_rules.yaml 的
indicators.left_side_platform.gap_levels，2026-12-06阿龜聯合課程但丁老師）。

事件定義：盤中最高碰到最近的左側壓力（缺口或整理平台，容忍度沿用
tolerance_pct），但收盤仍在壓力下方——也就是_step6_left_side_platform()新增
那條caveat會出聲的那幾天。這條提示不計分、不動既有的resistance_penalty，
本檔要回答的是「碰到壓力收不上去之後真的偏空嗎？」以及「缺口來源的壓力跟
整理平台來源的壓力表現有差嗎？」（缺口那一半是這次新增的，分開看才知道
它有沒有貢獻）。

判定直接跑既有的_step6_left_side_platform()，逐日只餵「當天為止」的資料。
比照test_washout_recovery_platform_second_leg_backtest.py的既有作法，這裡
呼叫_step6時不帶W底/M頭頸線（那需要先重跑一整條型態偵測依賴鏈），所以壓力
候選只有整理平台、前高、缺口三種來源，比線上實際跑的少了M頭頸線一種。

這是偏空訊號，所以主要看「下跌比例」：比無條件基準高才代表有辨識力。

用法（在專案資料夾內執行）：
    python3 test_gap_levels_backtest.py [FinMind_Token] [回測月數=24]
"""
import concurrent.futures
import os
import sys
from datetime import date, timedelta

import pandas as pd

from backtest_signal_log import FORWARD_WINDOWS, _forward_returns
from historical_backtest import WARMUP_CALENDAR_DAYS
from sop_decision import (_GAP_RESISTANCE_LABEL, _find_unfilled_gap_levels,
                          _step6_left_side_platform)
from stock_core import (FAST_MA, STOCK_NAME_MAP, get_stock_data, ma_slope,
                        run_all_indicators, unique_watchlist)

BACKTEST_MONTHS_DEFAULT = 24
MIN_TRUSTWORTHY_EVENTS = 30
RESISTANCE_TEST_MARK = "測試壓力未過"
TAIDING_CODE = "4927"         # 泰鼎-KY，用FinMind股票清單(TaiwanStockInfo)確認過


def _series(df_day: pd.DataFrame) -> tuple:
    """回傳 (全部測試壓力未過, 壓力來源是缺口, 壓力來源是平台/前高) 三個
    bool Series。"""
    all_hits, gap_hits, platform_hits = [], [], []
    for i in range(len(df_day)):
        window, latest = df_day.iloc[:i + 1], df_day.iloc[i]
        fast_slope_up = ma_slope(window, FAST_MA["日"]) == "上揚"
        caveats = []
        _step6_left_side_platform(window, "日", latest, fast_slope_up, [], caveats)
        marked = [c for c in caveats if RESISTANCE_TEST_MARK in c]
        all_hits.append(bool(marked))
        gap_hits.append(any(_GAP_RESISTANCE_LABEL in c for c in marked))
        platform_hits.append(bool(marked) and not any(_GAP_RESISTANCE_LABEL in c for c in marked))
    idx = df_day.index
    return (pd.Series(all_hits, index=idx), pd.Series(gap_hits, index=idx),
            pd.Series(platform_hits, index=idx))


def _load_day(code: str, market: str, api_token: str, backtest_months: int) -> pd.DataFrame:
    today = date.today()
    backtest_start = today - timedelta(days=backtest_months * 30)
    fetch_start = (backtest_start - timedelta(days=WARMUP_CALENDAR_DAYS)).strftime("%Y-%m-%d")
    df_day = get_stock_data(code, market, fetch_start, str(today), api_token)
    if df_day.empty:
        return df_day
    df_day = run_all_indicators(df_day, "日")
    df_day = df_day.sort_values("date").reset_index(drop=True)
    df_day["date"] = df_day["date"].astype(str)
    return df_day


def analyze_one(name: str, code: str, market: str, api_token: str, backtest_months: int) -> dict:
    try:
        df_day = _load_day(code, market, api_token, backtest_months)
    except Exception as exc:  # noqa: BLE001
        return {"name": name, "code": code, "error": str(exc)}
    if df_day.empty:
        return {"name": name, "code": code, "error": "日線資料為空"}

    all_hits, gap_hits, platform_hits = _series(df_day)
    backtest_start = (date.today() - timedelta(days=backtest_months * 30)).strftime("%Y-%m-%d")
    recent_mask = df_day["date"] >= backtest_start

    def _collect(mask):
        out = []
        for idx in df_day.index[recent_mask & mask]:
            fwd = _forward_returns(df_day, df_day.loc[idx, "date"])
            out.append({f"fwd_ret_{n}d": fwd[n] for n in FORWARD_WINDOWS})
        return out

    return {
        "name": name, "code": code, "error": None,
        "all_events": _collect(all_hits),
        "gap_events": _collect(gap_hits),
        "platform_events": _collect(platform_hits),
        "baseline_events": _collect(pd.Series(True, index=df_day.index)),
    }


def run(api_token: str, backtest_months: int = BACKTEST_MONTHS_DEFAULT) -> list:
    watchlist = unique_watchlist(STOCK_NAME_MAP)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(analyze_one, name, code, market, api_token, backtest_months)
                   for name, code, market in watchlist]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
    return results


def _print_stats(label: str, events: list) -> None:
    df = pd.DataFrame(events)
    print(f"--- {label}（共{len(events)}筆）---")
    for n in FORWARD_WINDOWS:
        valid = df[f"fwd_ret_{n}d"].dropna() if not df.empty else pd.Series(dtype=float)
        if not len(valid):
            print(f"{n}日：無資料")
            continue
        warn = "　⚠️ 樣本數<30，不可信" if len(valid) < MIN_TRUSTWORTHY_EVENTS else ""
        print(f"{n}日：平均報酬 {valid.mean()*100:.2f}%　下跌比例 {(valid<0).mean()*100:.1f}%"
              f"　上漲比例 {(valid>0).mean()*100:.1f}%　(n={len(valid)}){warn}")


def check_taiding(api_token: str, backtest_months: int) -> None:
    """課程案例核對：泰鼎-KY最近有哪些未回補缺口、「51.7缺口壓力」對不對。"""
    print(f"\n=== 課程案例：泰鼎-KY（{TAIDING_CODE}）未回補缺口與壓力測試 ===")
    try:
        df_day = _load_day(TAIDING_CODE, "TW", api_token, backtest_months)
    except Exception as exc:  # noqa: BLE001
        print(f"⚠️ 抓取失敗：{exc}")
        return
    gap_supports, gap_resistances = _find_unfilled_gap_levels(df_day, "日")
    print(f"  最新一天（{df_day.iloc[-1]['date']}）的未回補缺口：")
    print(f"    支撐：{gap_supports or '無'}")
    print(f"    壓力：{gap_resistances or '無'}")
    all_hits, gap_hits, _platform_hits = _series(df_day)
    recent = df_day["date"] >= "2026-11-13"
    hit_days = df_day.loc[recent & all_hits, "date"].tolist()
    gap_days = df_day.loc[recent & gap_hits, "date"].tolist()
    print(f"  11/13之後觸發「測試壓力未過」的交易日：{hit_days or '無'}")
    print(f"    其中壓力來源是缺口的：{gap_days or '無'}")


if __name__ == "__main__":
    token_arg = sys.argv[1] if len(sys.argv) > 1 else ""
    api_token = token_arg or os.environ.get("FINMIND_TOKEN", "")
    months_arg = int(sys.argv[2]) if len(sys.argv) > 2 else BACKTEST_MONTHS_DEFAULT

    results = run(api_token, months_arg)
    for r in results:
        if r.get("error"):
            print(f"⚠️ {r['name']}（{r['code']}）：{r['error']}")

    ok = [r for r in results if not r.get("error")]
    print(f"\n=== 回測{months_arg}個月，{len(ok)}檔加總（unique_watchlist(STOCK_NAME_MAP)）===\n")
    buckets = {"all_events": [], "gap_events": [], "platform_events": [], "baseline_events": []}
    for r in ok:
        for key in buckets:
            buckets[key].extend(r[key])

    _print_stats("測試壓力未過（全部來源）", buckets["all_events"])
    print()
    _print_stats("測試壓力未過（壓力來源＝未回補向下跳空缺口，本次新增）", buckets["gap_events"])
    print()
    _print_stats("測試壓力未過（壓力來源＝整理平台／前高，既有候選）", buckets["platform_events"])
    print()
    _print_stats("無條件基準（隨便哪天進場）", buckets["baseline_events"])

    check_taiding(api_token, months_arg)

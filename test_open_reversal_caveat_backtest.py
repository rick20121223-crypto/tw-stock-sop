"""
回測規則1「開高走低＋爆量＋收破今開」（sop_rules.yaml 的
indicators.four_key_prices.open_reversal_caveat，2026-12-06阿龜聯合課程
但丁老師4927泰鼎-KY 2026-11-12案例）。

這條規則目前只附加caveat提示、不計分、不改conclusion，本檔的用途是回答
「這個條件後續真的偏空嗎？」以及「volume_spike_ratio該設多少？」——課程
只說「爆量」沒給倍數，預設2.0是暫定值（泰鼎那天是均量的4.09倍），這裡用
1.5／2.0／3.0三組各跑一次比較。

條件判定直接呼叫 sop_decision._detect_open_reversal()（逐日只餵「當天為止」
的資料，不用未來資訊），不在這裡另寫一套條件，避免回測跟線上規則對不上。
倍數用直接改 RULES 的方式切換，比照 test_cci_confirm_bars_isolated_compare.py。

這是偏空訊號，所以主要看「下跌比例」：比無條件基準高才代表有辨識力。

用法（在專案資料夾內執行）：
    python3 test_open_reversal_caveat_backtest.py [FinMind_Token] [回測月數=24]
"""
import concurrent.futures
import os
import sys
from datetime import date, timedelta

import pandas as pd

from backtest_signal_log import FORWARD_WINDOWS, _forward_returns
from historical_backtest import WARMUP_CALENDAR_DAYS
from sop_decision import (RULES, _detect_open_reversal, _find_platform_support_resistance,
                          _find_unfilled_gap_levels)
from stock_core import STOCK_NAME_MAP, get_stock_data, run_all_indicators, unique_watchlist

BACKTEST_MONTHS_DEFAULT = 24
VOLUME_SPIKE_RATIOS = (1.5, 2.0, 3.0)
MIN_TRUSTWORTHY_EVENTS = 30   # 任一天期樣本數低於此值 → 明講「不可信」
TAIDING_CODE = "4927"         # 泰鼎-KY，用FinMind股票清單(TaiwanStockInfo)確認過
TAIDING_CASE_DATE = "2026-11-12"


def _event_series(df_day: pd.DataFrame) -> pd.Series:
    """逐日呼叫_detect_open_reversal()，模擬「當天只看得到當天為止的歷史
    資料」。回傳bool Series。"""
    flags = [_detect_open_reversal(df_day.iloc[:i + 1], "日", df_day.iloc[i]) is not None
             for i in range(len(df_day))]
    return pd.Series(flags, index=df_day.index)


def _level2_series(df_day: pd.DataFrame, events: pd.Series) -> pd.Series:
    """第二級（收盤同時跌破左側支撐）。支撐候選＝整理平台/前低/（本次新增的）
    未回補向上缺口，跟_open_reversal_caveat()線上用的同一組來源。只在第一級
    成立的那幾天才算，其餘直接False，省掉每天重跑一次pivot偵測。"""
    flags = []
    for i in range(len(df_day)):
        if not events.iloc[i]:
            flags.append(False)
            continue
        window = df_day.iloc[:i + 1]
        latest = df_day.iloc[i]
        levels = _find_platform_support_resistance(window, "日", latest)
        if levels is None:
            flags.append(False)
            continue
        gap_supports, _gap_resistances = _find_unfilled_gap_levels(window, "日")
        supports = list(levels[0]) + gap_supports
        flags.append(any(lvl > latest["close"] for lvl, _src in supports))
    return pd.Series(flags, index=df_day.index)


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


def fetch_one(name: str, code: str, market: str, api_token: str, backtest_months: int) -> dict:
    """只負責抓資料＋算指標。訊號判定刻意不放在這裡——volume_spike_ratio是
    改全域RULES切換的，跟ThreadPoolExecutor混在一起會讓幾個執行緒互相踩到
    別人設的倍數（實測同一組資料ratio=2.0會從302筆掉到267筆）。所以抓資料
    平行、訊號判定單執行緒。"""
    try:
        df_day = _load_day(code, market, api_token, backtest_months)
    except Exception as exc:  # noqa: BLE001
        return {"name": name, "code": code, "error": str(exc), "df": None}
    if df_day.empty:
        return {"name": name, "code": code, "error": "日線資料為空", "df": None}
    if "volume" not in df_day.columns or df_day["volume"].isna().all():
        return {"name": name, "code": code, "error": "無成交量資料，爆量條件無法判定", "df": None}
    return {"name": name, "code": code, "error": None, "df": df_day}


def run(api_token: str, backtest_months: int = BACKTEST_MONTHS_DEFAULT) -> list:
    watchlist = unique_watchlist(STOCK_NAME_MAP)
    fetched = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(fetch_one, name, code, market, api_token, backtest_months)
                   for name, code, market in watchlist]
        for future in concurrent.futures.as_completed(futures):
            fetched.append(future.result())

    backtest_start = (date.today() - timedelta(days=backtest_months * 30)).strftime("%Y-%m-%d")
    results = []
    for item in fetched:
        if item["error"]:
            results.append({k: item[k] for k in ("name", "code", "error")})
            continue
        df_day = item["df"]
        recent_mask = df_day["date"] >= backtest_start

        def _collect(mask, df_day=df_day, recent_mask=recent_mask):
            out = []
            for idx in df_day.index[recent_mask & mask]:
                fwd = _forward_returns(df_day, df_day.loc[idx, "date"])
                out.append({f"fwd_ret_{n}d": fwd[n] for n in FORWARD_WINDOWS})
            return out

        result = {"name": item["name"], "code": item["code"], "error": None,
                  "baseline_events": _collect(pd.Series(True, index=df_day.index))}
        for ratio in VOLUME_SPIKE_RATIOS:
            RULES["indicators"]["four_key_prices"]["open_reversal_caveat"]["volume_spike_ratio"] = ratio
            events = _event_series(df_day)
            result[f"ratio_{ratio}_events"] = _collect(events)
            result[f"ratio_{ratio}_level2_events"] = _collect(_level2_series(df_day, events))
        results.append(result)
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
    """課程案例核對：泰鼎-KY 2026-11-12當天這條規則實際有沒有觸發。"""
    print(f"\n=== 課程案例：泰鼎-KY（{TAIDING_CODE}）{TAIDING_CASE_DATE} 實際觸發狀況 ===")
    try:
        df_day = _load_day(TAIDING_CODE, "TW", api_token, backtest_months)
    except Exception as exc:  # noqa: BLE001
        print(f"⚠️ 抓取失敗：{exc}")
        return
    hit = df_day.index[df_day["date"] == TAIDING_CASE_DATE]
    if not len(hit):
        print(f"⚠️ 資料裡沒有 {TAIDING_CASE_DATE} 這個交易日")
        return
    i = hit[0]
    window, latest = df_day.iloc[:i + 1], df_day.iloc[i]
    print(f"當日：開{latest['open']}／高{latest['max']}／低{latest['min']}／收{latest['close']}"
          f"／量{latest['volume']/1000:,.0f}張")
    for ratio in VOLUME_SPIKE_RATIOS:
        RULES["indicators"]["four_key_prices"]["open_reversal_caveat"]["volume_spike_ratio"] = ratio
        detail = _detect_open_reversal(window, "日", latest)
        if detail is None:
            print(f"  volume_spike_ratio={ratio}：未觸發")
        else:
            levels = _find_platform_support_resistance(window, "日", latest)
            gap_supports, _gap_resistances = _find_unfilled_gap_levels(window, "日")
            supports = (list(levels[0]) if levels else []) + gap_supports
            broken = [(lvl, src) for lvl, src in supports if lvl > latest["close"]]
            print(f"  volume_spike_ratio={ratio}：✅ 第一級觸發"
                  f"（量為20日均量{detail['volume_ma']/1000:,.0f}張的{detail['volume_ratio']:.2f}倍）"
                  f"；第二級（收破左側支撐）{'✅ 觸發 ' + str(broken) if broken else '未觸發'}")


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
    for ratio in VOLUME_SPIKE_RATIOS:
        bucket, bucket2 = [], []
        for r in ok:
            bucket.extend(r[f"ratio_{ratio}_events"])
            bucket2.extend(r[f"ratio_{ratio}_level2_events"])
        _print_stats(f"規則1 第一級　volume_spike_ratio={ratio}", bucket)
        print()
        _print_stats(f"規則1 第二級（同時收破左側支撐）　volume_spike_ratio={ratio}", bucket2)
        print()
    baseline = []
    for r in ok:
        baseline.extend(r["baseline_events"])
    _print_stats("無條件基準（隨便哪天進場）", baseline)

    check_taiding(api_token, months_arg)

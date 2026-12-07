"""
回測規則2「OBV高檔假轉強」（sop_rules.yaml 的
indicators.volume.obv_bull_trap_caveat，2026-12-06阿龜聯合課程但丁老師）。

條件：規則1（開高走低＋爆量＋收破今開，open_reversal_caveat）成立，而且
同一天OBV均線判定上揚——也就是現行_step4_volume()還在給rising_bonus那1分
的情況。課程講的是誘多出貨：量把OBV往上勾，價格卻是爆量收低。

本檔要回答的是「這個組合比單純的規則1更偏空嗎？」以及「該不該打開
obv_bull_trap_suppress_bonus（取消那1分）？」——預設false維持現狀，等這裡
有結論再決定，不要未驗證就改預設行為。

條件判定呼叫既有函式（_detect_open_reversal + _step4_volume），逐日只餵
「當天為止」的資料，不另寫一套。volume_spike_ratio沿用sop_rules.yaml目前
的設定值（規則1的倍數比較在test_open_reversal_caveat_backtest.py）。

用法（在專案資料夾內執行）：
    python3 test_obv_bull_trap_caveat_backtest.py [FinMind_Token] [回測月數=24]
"""
import concurrent.futures
import os
import sys
from datetime import date, timedelta

import pandas as pd

from backtest_signal_log import FORWARD_WINDOWS, _forward_returns
from historical_backtest import WARMUP_CALENDAR_DAYS
from sop_decision import RULES, _detect_open_reversal, _step4_volume
from stock_core import STOCK_NAME_MAP, get_stock_data, run_all_indicators, unique_watchlist

BACKTEST_MONTHS_DEFAULT = 24
MIN_TRUSTWORTHY_EVENTS = 30
TAIDING_CODE = "4927"         # 泰鼎-KY，用FinMind股票清單(TaiwanStockInfo)確認過
TAIDING_CASE_DATE = "2026-11-12"


def _obv_rising(df_day: pd.DataFrame, i: int) -> bool:
    """當天OBV是否被判定上揚（volume_bias>0），直接走_step4_volume()。"""
    window = df_day.iloc[:i + 1]
    volume_bias, _confirm = _step4_volume(window, "日", df_day.iloc[i], False, [], [])
    return volume_bias > 0


def _series(df_day: pd.DataFrame) -> tuple:
    """回傳 (規則1成立, 規則1且OBV上揚, 規則1但OBV未上揚) 三個bool Series。"""
    rule1, bull_trap, rule1_obv_not_up = [], [], []
    for i in range(len(df_day)):
        hit = _detect_open_reversal(df_day.iloc[:i + 1], "日", df_day.iloc[i]) is not None
        rule1.append(hit)
        if not hit:
            bull_trap.append(False)
            rule1_obv_not_up.append(False)
            continue
        obv_up = _obv_rising(df_day, i)
        bull_trap.append(obv_up)
        rule1_obv_not_up.append(not obv_up)
    idx = df_day.index
    return (pd.Series(rule1, index=idx), pd.Series(bull_trap, index=idx),
            pd.Series(rule1_obv_not_up, index=idx))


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
    if "OBV_MA" not in df_day.columns or df_day["OBV_MA"].isna().all():
        return {"name": name, "code": code, "error": "無OBV資料"}

    rule1, bull_trap, rule1_obv_not_up = _series(df_day)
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
        "rule1_events": _collect(rule1),
        "bull_trap_events": _collect(bull_trap),
        "rule1_obv_not_up_events": _collect(rule1_obv_not_up),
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
    rule1 = _detect_open_reversal(df_day.iloc[:i + 1], "日", df_day.iloc[i]) is not None
    volume_bias, _confirm = _step4_volume(df_day.iloc[:i + 1], "日", df_day.iloc[i], False, [], [])
    ratio = RULES["indicators"]["four_key_prices"]["open_reversal_caveat"]["volume_spike_ratio"]
    print(f"  規則1（volume_spike_ratio={ratio}）：{'✅ 觸發' if rule1 else '未觸發'}")
    print(f"  當天volume_bias={volume_bias}（>0代表OBV均線判定上揚）")
    print(f"  規則2（OBV高檔假轉強）：{'✅ 觸發' if rule1 and volume_bias > 0 else '未觸發'}")


if __name__ == "__main__":
    token_arg = sys.argv[1] if len(sys.argv) > 1 else ""
    api_token = token_arg or os.environ.get("FINMIND_TOKEN", "")
    months_arg = int(sys.argv[2]) if len(sys.argv) > 2 else BACKTEST_MONTHS_DEFAULT

    results = run(api_token, months_arg)
    for r in results:
        if r.get("error"):
            print(f"⚠️ {r['name']}（{r['code']}）：{r['error']}")

    ok = [r for r in results if not r.get("error")]
    ratio = RULES["indicators"]["four_key_prices"]["open_reversal_caveat"]["volume_spike_ratio"]
    print(f"\n=== 回測{months_arg}個月，{len(ok)}檔加總"
          f"（unique_watchlist(STOCK_NAME_MAP)，volume_spike_ratio={ratio}）===\n")
    buckets = {"rule1_events": [], "bull_trap_events": [],
               "rule1_obv_not_up_events": [], "baseline_events": []}
    for r in ok:
        for key in buckets:
            buckets[key].extend(r[key])

    _print_stats("規則1單獨（對照用）", buckets["rule1_events"])
    print()
    _print_stats("規則2：規則1 + OBV均線仍上揚（誘多出貨）", buckets["bull_trap_events"])
    print()
    _print_stats("對照組：規則1 + OBV均線未上揚", buckets["rule1_obv_not_up_events"])
    print()
    _print_stats("無條件基準（隨便哪天進場）", buckets["baseline_events"])

    check_taiding(api_token, months_arg)

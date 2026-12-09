"""
比較「未回補向下跳空缺口要不要真的參與 resistance_penalty 計分」
（sop_rules.yaml 的 indicators.left_side_platform.gap_levels.
resistance_participates_in_scoring，預設false＝只做提示）。

為什麼測這個：test_gap_levels_backtest.py的結果裡，2026-12-06課程那三條
新規則只有「缺口來源的測試壓力未過」這一半有偏空證據（24個月/21檔，20日
平均-2.30%、下跌50.6%，n=172；無條件基準+6.31%/40.7%），平台來源那組跟
基準沒差。所以值得問：讓缺口壓力真的扣分，會不會比只提示更好？

這個開關是**雙向**的，不是單純多扣分——缺口若比平台更靠近收盤價，會「搶走」
Step6挑「最近壓力」的位置，原本會觸發的平台扣分反而可能消失。所以兩個方向
都要量。

兩段：
  第一段（24個月，便宜）：只跑_step6_left_side_platform()，開/關各一次，
    找出bias真的改變的那些天，分成「新增扣分」「扣分被移除」兩組，看5/10/20
    日報酬與下跌比例，跟既有平台扣分那組和無條件基準比。
  第二段（只跑第一段找到的那些天，所以仍涵蓋完整24個月）：對那些天跑完整
    evaluate_timeframe()開/關各一次，統計conclusion實際怎麼變。bias相同的
    日子整份評估一定相同（bias只進score），所以只跑有差的那些天不是抽樣、
    是精確值。

第⑤組（2026-12-09新增）量的是另一件事：gap_levels.resistance_escalated_
caveat 那條「測試壓力未過（缺口級）」提示**自己**的觸發條件（最近壓力是未
回補缺口 + 今開未過昨高）。不要拿第①組的數字去背書那條提示——①多了一個
隱含條件「平台原本不會警告」，範圍比較窄（21檔/24個月實測88 vs 97），成績
也比較好看。提示文字裡引用的數字一律取自第⑤組。

這是偏空訊號，所以「新增扣分」那組要比基準更容易下跌才算有效；「扣分被
移除」那組如果反而偏空，代表這個開關把有用的警告弄掉了。

用法（在專案資料夾內執行）：
    python3 test_gap_resistance_scoring_compare.py [FinMind_Token] [回測月數=24]
"""
import concurrent.futures
import os
import sys
from collections import Counter
from datetime import date, timedelta

import pandas as pd

from backtest_signal_log import FORWARD_WINDOWS, _forward_returns
from historical_backtest import WARMUP_CALENDAR_DAYS
from sop_decision import (_GAP_LABELS, RULES, _step6_left_side_platform,
                          evaluate_timeframe)
from stock_core import (FAST_MA, STOCK_NAME_MAP, get_stock_data, ma_slope,
                        run_all_indicators, unique_watchlist)

BACKTEST_MONTHS_DEFAULT = 24
MIN_TRUSTWORTHY_EVENTS = 30
SWITCH_PATH = ("indicators", "left_side_platform", "gap_levels",
               "resistance_participates_in_scoring")
ESCALATED_MARK = "測試壓力未過（缺口級）"


def _set_switch(on: bool) -> None:
    node = RULES
    for key in SWITCH_PATH[:-1]:
        node = node[key]
    node[SWITCH_PATH[-1]] = on


def _step6_bias(window: pd.DataFrame, latest: pd.Series, fast_slope_up: bool) -> tuple:
    """回傳 (bias, 觸發扣分的壓力來源或None, 有沒有出「缺口級」升級提示)。
    來源從reasons文字判斷——_step6只回傳bias，沒有結構化地吐出是哪個壓力
    觸發的。"""
    reasons, caveats = [], []
    bias, _supports = _step6_left_side_platform(window, "日", latest, fast_slope_up,
                                                reasons, caveats)
    src = None
    for r in reasons:
        if "宜獲利了結不凹單" in r:
            src = "缺口" if any(label in r for label in _GAP_LABELS) else "平台/前高"
    escalated = any(ESCALATED_MARK in c for c in caveats)
    return bias, src, escalated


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
    """抓資料平行、判定單執行緒：開關是改全域RULES切換的，跟
    ThreadPoolExecutor混在一起幾個執行緒會互相踩到別人設的值。"""
    try:
        df_day = _load_day(code, market, api_token, backtest_months)
    except Exception as exc:  # noqa: BLE001
        return {"name": name, "code": code, "error": str(exc), "df": None}
    if df_day.empty:
        return {"name": name, "code": code, "error": "日線資料為空", "df": None}
    return {"name": name, "code": code, "error": None, "df": df_day}


def analyze_one(name: str, df_day: pd.DataFrame, backtest_start: str) -> dict:
    """逐日比較開/關兩種設定下的Step6 bias。"""
    rows = []
    for i in range(len(df_day)):
        if df_day.loc[i, "date"] < backtest_start:
            continue
        window, latest = df_day.iloc[:i + 1], df_day.iloc[i]
        fast_slope_up = ma_slope(window, FAST_MA["日"]) == "上揚"
        _set_switch(False)
        bias_off, src_off, escalated = _step6_bias(window, latest, fast_slope_up)
        _set_switch(True)
        bias_on, src_on, _esc_on = _step6_bias(window, latest, fast_slope_up)
        rows.append({"i": i, "date": df_day.loc[i, "date"],
                     "bias_off": bias_off, "bias_on": bias_on,
                     "src_off": src_off, "src_on": src_on,
                     "escalated": escalated})
    return {"name": name, "rows": pd.DataFrame(rows)}


def _collect(df_day: pd.DataFrame, indices) -> list:
    out = []
    for idx in indices:
        fwd = _forward_returns(df_day, df_day.loc[idx, "date"])
        out.append({f"fwd_ret_{n}d": fwd[n] for n in FORWARD_WINDOWS})
    return out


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


if __name__ == "__main__":
    token_arg = sys.argv[1] if len(sys.argv) > 1 else ""
    api_token = token_arg or os.environ.get("FINMIND_TOKEN", "")
    months_arg = int(sys.argv[2]) if len(sys.argv) > 2 else BACKTEST_MONTHS_DEFAULT
    backtest_start = (date.today() - timedelta(days=months_arg * 30)).strftime("%Y-%m-%d")

    watchlist = unique_watchlist(STOCK_NAME_MAP)
    fetched = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(fetch_one, name, code, market, api_token, months_arg)
                   for name, code, market in watchlist]
        for future in concurrent.futures.as_completed(futures):
            fetched.append(future.result())
    for item in fetched:
        if item["error"]:
            print(f"⚠️ {item['name']}（{item['code']}）：{item['error']}")

    ok = [item for item in fetched if not item["error"]]
    buckets = {"added": [], "removed": [], "existing_platform": [], "escalated": [],
               "baseline": []}
    changed_days = []      # (name, df, i) 第二段要跑完整評估的日子
    for item in ok:
        df_day, name = item["df"], item["name"]
        res = analyze_one(name, df_day, backtest_start)
        rows = res["rows"]
        if rows.empty:
            continue
        diff = rows[rows["bias_off"] != rows["bias_on"]]
        added = diff[diff["bias_on"] < diff["bias_off"]]    # 開關打開後多扣分
        removed = diff[diff["bias_on"] > diff["bias_off"]]  # 開關打開後扣分消失
        existing = rows[(rows["src_off"] == "平台/前高") & (rows["bias_off"] == rows["bias_on"])]
        buckets["added"].extend(_collect(df_day, added["i"].tolist()))
        buckets["removed"].extend(_collect(df_day, removed["i"].tolist()))
        buckets["existing_platform"].extend(_collect(df_day, existing["i"].tolist()))
        buckets["escalated"].extend(_collect(df_day, rows[rows["escalated"]]["i"].tolist()))
        buckets["baseline"].extend(_collect(df_day, rows["i"].tolist()))
        changed_days.extend((name, df_day, int(i)) for i in diff["i"].tolist())

    print(f"\n=== 第一段：Step6 bias 比較（回測{months_arg}個月，{len(ok)}檔，"
          f"unique_watchlist(STOCK_NAME_MAP)）===\n")
    _print_stats("① 開關打開後「新增」的缺口壓力扣分", buckets["added"])
    print()
    _print_stats("② 開關打開後「被移除」的平台壓力扣分（缺口搶走最近壓力）", buckets["removed"])
    print()
    _print_stats("③ 既有平台壓力扣分（開/關都一樣，對照用）", buckets["existing_platform"])
    print()
    _print_stats("④ 無條件基準（隨便哪天進場）", buckets["baseline"])
    print()
    # ⑤才是「升級版提示」文字裡該引用的那一組：它的觸發條件是「最近壓力是未
    # 回補缺口 + 今開未過昨高」，不要求「平台原本不會警告」，所以範圍比①稍寬
    # （21檔/24個月實測97 vs 88）。提示文字引用的數字必須是自己這組的。
    _print_stats("⑤ 升級版「測試壓力未過（缺口級）」提示實際觸發的那些天",
                 buckets["escalated"])

    print(f"\n=== 第二段：conclusion 實際變化（只跑bias有差的 {len(changed_days)} 天，"
          "bias相同的日子整份評估必然相同，故為精確值）===\n")
    transitions = Counter()
    changed_conclusion_idx = []
    for name, df_day, i in changed_days:
        window = df_day.iloc[:i + 1]
        _set_switch(False)
        v_off = evaluate_timeframe(window, "日")
        _set_switch(True)
        v_on = evaluate_timeframe(window, "日")
        transitions[(v_off.conclusion, v_on.conclusion)] += 1
        if v_off.conclusion != v_on.conclusion:
            changed_conclusion_idx.append((df_day, i))
    _set_switch(False)   # 還原預設，避免影響同一個process裡後續的呼叫

    same = sum(c for (a, b), c in transitions.items() if a == b)
    print(f"conclusion不變：{same} 天；conclusion改變：{len(changed_conclusion_idx)} 天")
    for (a, b), c in sorted(transitions.items(), key=lambda kv: -kv[1]):
        if a != b:
            print(f"  {a} → {b}：{c} 天")

    if changed_conclusion_idx:
        print()
        events = []
        for df_day, i in changed_conclusion_idx:
            events.extend(_collect(df_day, [i]))
        _print_stats("conclusion被這個開關改掉的那些天", events)

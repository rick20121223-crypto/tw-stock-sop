"""
test_gap_resistance_scoring_compare.py 的擴大樣本版。

為什麼要擴大：原本那份（21檔核心持股／24個月）第一段的「新增缺口壓力扣分」
有88筆、夠看出偏空傾向，但第二段真的被改掉conclusion的只有7天，樣本太小、
不可信——而「要不要打開這個開關」問的正是conclusion那一層的效果。

擴大方式完全比照 test_volume_bear_confirm_ma_gate_wide.py 的既有作法：
股票池沿用它的 wide_watchlist()（核心持股 + 產業龍頭股對照表，去重後約50檔），
回測期間從24個月拉長到36個月。其餘邏輯（開關切換、bias比對、conclusion
比對、forward return）全部 import 原本那份，不重複寫一份。

用法：
    python3 test_gap_resistance_scoring_compare_wide.py [FinMind_Token] [回測月數=36]
"""
import concurrent.futures
import os
import sys
from collections import Counter
from datetime import date, timedelta

from sop_decision import evaluate_timeframe
from test_gap_resistance_scoring_compare import (_collect, _print_stats, _set_switch,
                                                 analyze_one, fetch_one)
from test_volume_bear_confirm_ma_gate_wide import wide_watchlist

BACKTEST_MONTHS_DEFAULT = 36


if __name__ == "__main__":
    token_arg = sys.argv[1] if len(sys.argv) > 1 else ""
    api_token = token_arg or os.environ.get("FINMIND_TOKEN", "")
    months_arg = int(sys.argv[2]) if len(sys.argv) > 2 else BACKTEST_MONTHS_DEFAULT
    backtest_start = (date.today() - timedelta(days=months_arg * 30)).strftime("%Y-%m-%d")

    watchlist = wide_watchlist()
    print(f"股票池共 {len(watchlist)} 檔（核心持股 + 產業龍頭，去重後）")

    fetched = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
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
    changed_days = []
    for item in ok:
        df_day, name = item["df"], item["name"]
        rows = analyze_one(name, df_day, backtest_start)["rows"]
        if rows.empty:
            continue
        diff = rows[rows["bias_off"] != rows["bias_on"]]
        added = diff[diff["bias_on"] < diff["bias_off"]]
        removed = diff[diff["bias_on"] > diff["bias_off"]]
        existing = rows[(rows["src_off"] == "平台/前高") & (rows["bias_off"] == rows["bias_on"])]
        buckets["added"].extend(_collect(df_day, added["i"].tolist()))
        buckets["removed"].extend(_collect(df_day, removed["i"].tolist()))
        buckets["existing_platform"].extend(_collect(df_day, existing["i"].tolist()))
        buckets["escalated"].extend(_collect(df_day, rows[rows["escalated"]]["i"].tolist()))
        buckets["baseline"].extend(_collect(df_day, rows["i"].tolist()))
        changed_days.extend((name, df_day, int(i)) for i in diff["i"].tolist())

    print(f"\n=== 第一段：Step6 bias 比較（回測{months_arg}個月，{len(ok)}/{len(watchlist)}檔）===\n")
    _print_stats("① 開關打開後「新增」的缺口壓力扣分", buckets["added"])
    print()
    _print_stats("② 開關打開後「被移除」的平台壓力扣分（缺口搶走最近壓力）", buckets["removed"])
    print()
    _print_stats("③ 既有平台壓力扣分（開/關都一樣，對照用）", buckets["existing_platform"])
    print()
    _print_stats("④ 無條件基準（隨便哪天進場）", buckets["baseline"])
    print()
    _print_stats("⑤ 升級版「測試壓力未過（缺口級）」提示實際觸發的那些天",
                 buckets["escalated"])

    print(f"\n=== 第二段：conclusion 實際變化（只跑bias有差的 {len(changed_days)} 天，為精確值）===\n")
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
    _set_switch(False)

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

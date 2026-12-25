"""
驗證「平台壓力挑戰失敗 → 均線跌破確認」(platform_reject_ma_confirm) 真的是
caveat-only：對全 watchlist 逐檔比對「規則開／關」兩次 evaluate_timeframe()
的 conclusion 與 score，必須完全一致。

這條規則只被允許新增 caveats（見 sop_rules.yaml 該區塊註解）。單元測試
test_platform_reject_ma_confirm.py 用合成資料驗過同一件事，這支是拿真實資料、
跑完整條 evaluate_timeframe()（含 combine 前的各週期）再確認一次。

用法（走FinMind免費額度，token可留空）：
    python3 verify_platform_reject_ma_confirm_no_score_change.py [FinMind_Token] [檔數上限]
"""
import concurrent.futures
import os
import sys
from datetime import date, timedelta

import sop_decision as sd
from historical_backtest import WARMUP_CALENDAR_DAYS
from sop_decision import RULES
from stock_core import get_stock_data, run_all_indicators
from test_volume_bear_confirm_ma_gate_wide import wide_watchlist

TIMEFRAMES = ("日", "週")   # 規則只適用日線；週線一起跑，確認沒有外溢


def _fetch(name: str, code: str, market: str, api_token: str) -> tuple:
    try:
        today = date.today()
        start = today - timedelta(days=400 + WARMUP_CALENDAR_DAYS)
        df = get_stock_data(code, market, start.strftime("%Y-%m-%d"), str(today), api_token)
        if df.empty:
            return code, None, "日線資料為空"
        return code, (name, df), None
    except Exception as exc:  # noqa: BLE001
        return code, None, str(exc)


def run(api_token: str, limit: int = None) -> int:
    watchlist = wide_watchlist()
    if limit:
        watchlist = watchlist[:limit]

    print(f"抓取日線（{len(watchlist)}檔）…")
    fetched, errors = {}, {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        futures = [executor.submit(_fetch, n, c, m, api_token) for n, c, m in watchlist]
        for future in concurrent.futures.as_completed(futures):
            code, payload, err = future.result()
            if err:
                errors[code] = err
            else:
                fetched[code] = payload
    for code, err in errors.items():
        print(f"⚠️ {code}：{err}")

    cfg = RULES["indicators"]["platform_reject_ma_confirm"]
    original = cfg["enabled"]
    mismatches, caveat_added = [], 0
    try:
        for code, (name, raw) in sorted(fetched.items()):
            for tf in TIMEFRAMES:
                df = run_all_indicators(raw.copy(), tf)
                cfg["enabled"] = False
                off = sd.evaluate_timeframe(df, tf)
                cfg["enabled"] = True
                on = sd.evaluate_timeframe(df, tf)
                if off.conclusion != on.conclusion or off.score != on.score \
                        or off.confidence != on.confidence:
                    mismatches.append(
                        f"{name}({code}) {tf}：off={off.conclusion}/{off.score}/{off.confidence}"
                        f" on={on.conclusion}/{on.score}/{on.confidence}")
                added = [c for c in on.caveats if c not in off.caveats]
                removed = [c for c in off.caveats if c not in on.caveats]
                if removed:
                    mismatches.append(f"{name}({code}) {tf}：開啟後少了既有提示 {removed}")
                for text in added:
                    if "平台壓力挑戰失敗" not in text:
                        mismatches.append(f"{name}({code}) {tf}：多出非本規則的提示 {text}")
                    else:
                        caveat_added += 1
                        print(f"  [{name} {code} {tf}] {text}")
    finally:
        cfg["enabled"] = original

    print(f"\n比對{len(fetched)}檔 × {len(TIMEFRAMES)}個週期；"
          f"本規則共新增{caveat_added}條caveat")
    if mismatches:
        print(f"❌ 有{len(mismatches)}處不一致：")
        for m in mismatches:
            print(f"  {m}")
        return 1
    print("✅ 所有 watchlist 的 conclusion / score / confidence 開關前後完全一致，"
          "且只新增本規則的 caveat")
    return 0


if __name__ == "__main__":
    token = (sys.argv[1] if len(sys.argv) > 1 else "") or os.environ.get("FINMIND_TOKEN", "")
    limit_arg = int(sys.argv[2]) if len(sys.argv) > 2 else None
    sys.exit(run(token, limit_arg))

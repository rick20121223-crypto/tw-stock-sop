"""
對照 indicators.ma_step.second_gate_bonus（日線站上10MA額外加1分）要不要拿掉。

背景2026-12-10：老師回答核心均線清單時說「日線結構中**可以把10MA剔除**，將
20、60、120搭配35MA生死線納入核心」。這削弱了這條加分的依據——但老師講的是
「核心均線該看哪幾條」，沒有直接說「不要用10MA當第二關加分」，兩件事不完全
等價。而且這1分接進 ma_bias → score → 結論，是真的會改判讀的改動，所以要
先對照再決定（比照 gap_levels.resistance_participates_in_scoring 那次）。

規則的確切條件（見 sop_decision._step2_ma）：只在 **日線** 且「收盤站上5MA
且5MA上揚」這個分支裡，再檢查收盤是否站上10MA才加分。所以它是純買方加分、
觸發條件比想像中窄。

★ 判讀標準（這次刻意不只看報酬平均——那是2026-12-10兩支回測學到的教訓）：
重點是「**真正改掉conclusion的有幾天、方向對不對**」。拿掉這1分只會讓買訊
變少（它是買方加分），所以要看的是：被這1分推上去的那些天，事後表現是不是
真的比較好。如果不是，那1分只是在製造多餘的買訊。

做法：逐日切df丟進真正的 evaluate_timeframe（不重建判讀邏輯）。只在閘門
實際觸發的日子跑兩次（bonus=1 / bonus=0），其他日子兩種設定結果必然相同、
不用重算。
⚠️ 切換 RULES 是改全域狀態，所以**評估階段必須單執行緒**；只有抓資料那段
用多執行緒（I/O bound）。混用會讓結果互相污染。

用法（日線走FinMind免費額度，token可留空）：
    python3 test_second_gate_10ma_compare.py [FinMind_Token] [回測月數=24] [檔數上限]
"""
import concurrent.futures
import os
import sys
from datetime import date, timedelta

import pandas as pd

import sop_decision as sd
from backtest_signal_log import FORWARD_WINDOWS, _forward_returns
from historical_backtest import WARMUP_CALENDAR_DAYS
from sop_decision import RULES, evaluate_timeframe
from stock_core import FAST_MA, get_stock_data, ma_slope, run_all_indicators
from test_volume_bear_confirm_ma_gate_wide import wide_watchlist

MONTHS_DEFAULT = 24


def _fetch_one(name: str, code: str, market: str, api_token: str, months: int) -> tuple:
    """只負責抓資料＋算指標（I/O bound，可平行）。"""
    try:
        today = date.today()
        start = today - timedelta(days=months * 30)
        fetch_start = (start - timedelta(days=WARMUP_CALENDAR_DAYS)).strftime("%Y-%m-%d")
        df = get_stock_data(code, market, fetch_start, str(today), api_token)
        if df.empty:
            return code, None, "日線資料為空"
        df = run_all_indicators(df, "日").sort_values("date").reset_index(drop=True)
        df["date"] = df["date"].astype(str)
        return code, (name, df, start.strftime("%Y-%m-%d")), None
    except Exception as exc:  # noqa: BLE001
        return code, None, str(exc)


def _gate_fires(df: pd.DataFrame, i: int) -> bool:
    """重現 _step2_ma 裡 second_gate 的觸發條件（日線）。"""
    latest = df.iloc[i]
    fast_col = FAST_MA["日"]
    second = RULES["indicators"]["ma_step"].get("second_gate_ma")
    if not second or pd.isna(latest.get(fast_col)) or pd.isna(latest.get(second)):
        return False
    if latest["close"] < latest[fast_col]:
        return False
    slope_lookback = RULES["indicators"]["ma_slope"]["lookback"]
    if ma_slope(df.iloc[: i + 1], fast_col, lookback=slope_lookback) != "上揚":
        return False
    return bool(latest["close"] >= latest[second])


def _evaluate_both(df: pd.DataFrame, i: int) -> tuple:
    """回傳 (有加分的結論, 沒加分的結論)。單執行緒專用（會改全域RULES）。"""
    day_slice = df.iloc[: i + 1]
    cfg = RULES["indicators"]["ma_step"]
    original = cfg["second_gate_bonus"]
    try:
        cfg["second_gate_bonus"] = original
        v_on = evaluate_timeframe(day_slice, "日")
        cfg["second_gate_bonus"] = 0
        v_off = evaluate_timeframe(day_slice, "日")
    finally:
        cfg["second_gate_bonus"] = original
    return v_on, v_off


if __name__ == "__main__":
    token = (sys.argv[1] if len(sys.argv) > 1 else "") or os.environ.get("FINMIND_TOKEN", "")
    months = int(sys.argv[2]) if len(sys.argv) > 2 else MONTHS_DEFAULT
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else None

    watchlist = wide_watchlist()
    if limit:
        watchlist = watchlist[:limit]

    # 階段1：平行抓資料
    loaded, errors = [], {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        futures = [executor.submit(_fetch_one, n, c, m, token, months)
                   for n, c, m in watchlist]
        for future in concurrent.futures.as_completed(futures):
            code, payload, err = future.result()
            if err:
                errors[code] = err
            else:
                loaded.append((code, payload))
    for code, err in errors.items():
        print(f"⚠️ {code}：{err}")
    if not loaded:
        print("沒有抓到任何資料。")
        sys.exit(0)

    # 階段2：單執行緒評估（會切換全域RULES，不可平行）
    gate_days, changed, baseline = 0, [], []
    total_days = 0
    for code, (name, df, start_str) in loaded:
        for i, as_of in enumerate(df["date"]):
            if as_of < start_str:
                continue
            total_days += 1
            # baseline：同一批股票、同一個窗口的無條件forward return，當對照
            b = {"code": code}
            bfwd = _forward_returns(df, as_of)
            for n in FORWARD_WINDOWS:
                b[f"fwd_ret_{n}d"] = bfwd[n]
            baseline.append(b)
            if not _gate_fires(df, i):
                continue
            gate_days += 1
            v_on, v_off = _evaluate_both(df, i)
            if v_on.conclusion == v_off.conclusion:
                continue
            row = {"name": name, "code": code, "date": as_of,
                   "close": float(df.iloc[i]["close"]),
                   "有加分": v_on.conclusion, "沒加分": v_off.conclusion,
                   "score_on": v_on.score, "score_off": v_off.score}
            fwd = _forward_returns(df, as_of)
            for n in FORWARD_WINDOWS:
                row[f"fwd_ret_{n}d"] = fwd[n]
            changed.append(row)

    print(f"\n回測{months}個月，{len(loaded)}檔，共{total_days}個交易日")
    print(f"閘門實際觸發：{gate_days}天（{gate_days / total_days:.1%}）")
    print(f"★其中真正改掉conclusion的：{len(changed)}天"
          f"（{len(changed) / total_days:.2%} of 全部交易日）\n")

    bdf = pd.DataFrame(baseline)
    print("baseline（同一批股票同一窗口的全部交易日）：")
    for n in FORWARD_WINDOWS:
        valid = bdf[f"fwd_ret_{n}d"].dropna()
        if not valid.empty:
            print(f"  之後{n}日：平均報酬 {round(valid.mean() * 100, 2)}%　"
                  f"下跌比例 {round((valid < 0).mean() * 100, 1)}%")
    print()

    if not changed:
        print("這1分從來沒有改變過任何一天的結論——那它就只是個不影響判讀的")
        print("裝飾，拿掉沒有風險（但也沒有收益）。")
        sys.exit(0)

    cdf = pd.DataFrame(changed)
    print("改掉結論的方向分佈（有加分 → 沒加分）：")
    for (on, off), grp in cdf.groupby(["有加分", "沒加分"]):
        print(f"  {on} → {off}：{len(grp)}天")
        for n in FORWARD_WINDOWS:
            valid = grp[f"fwd_ret_{n}d"].dropna()
            if valid.empty:
                continue
            print(f"    之後{n}日：平均報酬 {round(valid.mean() * 100, 2)}%　"
                  f"下跌比例 {round((valid < 0).mean() * 100, 1)}%")
    print()
    print("讀法：這1分只會讓結論更偏多，但會以兩種方式表現，要分開看——")
    print("  (A)把買訊升級（例如 買進→加碼）：要看被推上去那些天事後是否真的更好。")
    print("     若不如baseline，那是多餘的加碼訊號。")
    print("  (B)把賣訊擋掉（例如 賣出減碼→觀望）：這個方向風險不同——擋錯賣訊的")
    print("     代價是抱著部位下跌。若那些天事後明顯偏空，這1分是有害的。")
    print("拿掉這1分只會讓判讀更保守，所以證據門檻不必像「拆掉保守防線」那麼高；")
    print("但也不能只因為老師說10MA不是核心均線就拿掉——看哪幾條 ≠ 不能用它加分。")

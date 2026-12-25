"""
回測「平台壓力挑戰失敗 → 均線跌破確認」(platform_reject_ma_confirm) 的預測力。

規則2026-12-24依但丁老師2026-12-22答覆學生新增（見 sop_rules.yaml
indicators.platform_reject_ma_confirm、sop_decision.py
_detect_platform_reject_ma_confirm）。老師說的是「先看平台壓力，後續均線
跌破確認」，但**沒說是哪一條均線、也沒給天數**（35MA是學生提的），所以
confirm_ma / lookback_bars 是本 repo 暫定的，要靠這支腳本決定。

⚠️ 老師舉的2209元平台是台積電**期貨**的價位，不能拿去驗2330現貨，所以這裡
   沒有「照案例重現」這一步，只有統計。

要回答的核心問題：
    加上「均線跌破確認」這個第二階段，是否真的比只看平台更準？
判讀方式：第一階段（只看平台）那一組，跟第一＋第二階段（加均線確認）那一組，
拿同環境的 baseline 當對照比「下跌比例」與「平均報酬」。若確認組沒有比第一
階段組更偏空，第二階段就只是在砍樣本數、沒有加資訊——結果不支持也要照實寫進
sop_rules.yaml 註解，不要為了通過而調參數。

股票池與期間比照既有回測（test_limit_up_reversal_backtest.py 等）：
wide_watchlist() 的64檔／36個月。大盤多空環境定義沿用
test_exposure_signals_bear_regime.market_regime()（收盤vs MA35與其斜率）。

條件直接呼叫 production 的 _detect_platform_reject_ma_confirm()，不自己再寫
一套。為了跑得完，對 _find_platform_support_resistance() 加了一層記憶化
（見 _memo_find）——**只是快取，不改任何條件**。

⚠️ 單執行緒跑完約15~25分鐘（抓資料平行、算分組不平行，避免多執行緒同時改
   RULES 的全域設定）。用法：
    python3 test_platform_reject_ma_confirm_backtest.py [FinMind_Token] [月數=36] [檔數上限]
"""
import concurrent.futures
import os
import sys
import threading
from datetime import date, timedelta

import pandas as pd

import sop_decision as sd
from backtest_signal_log import FORWARD_WINDOWS, _forward_returns
from historical_backtest import WARMUP_CALENDAR_DAYS
from sop_decision import RULES
from stock_core import get_stock_data, run_all_indicators
from test_exposure_signals_bear_regime import market_regime
from test_volume_bear_confirm_ma_gate_wide import wide_watchlist

BACKTEST_MONTHS_DEFAULT = 36
CONFIRM_MA_GRID = ("MA5", "MA20", "MA35")
LOOKBACK_GRID = (3, 5, 10)
REGIMES = ("空頭", "中性", "多頭")

# ------------------------------------------------------------------
# _find_platform_support_resistance() 記憶化。
# 規則本身要求「事件日的平台價位用那一天（含）以前的資料重算」，所以一天會
# 算lookback_bars次、九組參數又各算一次——同一支股票同一根K棒的平台其實
# 完全一樣（平台定義不含confirm_ma/lookback_bars），不快取的話要跑好幾小時。
# key用(股票代號, timeframe, 切片長度)：所有切片都是同一支df的prefix，切片
# 長度就唯一對應到那一根K棒，不會跨股票撞號。
# 有傳頸線參數時直接走原函式（本規則不傳，走到那條路就代表不是這裡的呼叫）。
# ------------------------------------------------------------------
_local = threading.local()
_memo: dict = {}
_orig_find = sd._find_platform_support_resistance


def _memo_find(df, tf, latest, w_bottom_neckline=None, m_top_neckline=None):
    code = getattr(_local, "code", None)
    if code is None or w_bottom_neckline is not None or m_top_neckline is not None:
        return _orig_find(df, tf, latest, w_bottom_neckline, m_top_neckline)
    key = (code, tf, len(df))
    if key not in _memo:
        _memo[key] = _orig_find(df, tf, latest)
    return _memo[key]


sd._find_platform_support_resistance = _memo_find


def _fetch_one(name: str, code: str, market: str, api_token: str, months: int) -> tuple:
    """只負責抓資料＋算指標（平行），不做任何判定。"""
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


def _baseline_rows(name: str, code: str, df: pd.DataFrame, start_str: str) -> list:
    rows = []
    for as_of in df["date"]:
        if as_of < start_str:
            continue
        fwd = _forward_returns(df, as_of)
        row = {"name": name, "code": code, "date": as_of}
        for n in FORWARD_WINDOWS:
            row[f"fwd_ret_{n}d"] = fwd[n]
        rows.append(row)
    return rows


def _event_rows(name: str, code: str, df: pd.DataFrame, start_str: str) -> list:
    """用目前RULES裡的confirm_ma/lookback_bars掃一遍，收第一階段成立的日子。"""
    rows = []
    _local.code = code
    try:
        for i, as_of in enumerate(df["date"]):
            if as_of < start_str:
                continue
            detail = sd._detect_platform_reject_ma_confirm(df.iloc[: i + 1], "日", df.iloc[i])
            if detail is None:
                continue
            row = {
                "name": name, "code": code, "date": as_of,
                "platform": detail["platform"],
                "stage1_kind": detail["stage1_kind"],
                "confirmed": detail["confirmed"],
                "never_above_ma": detail["never_above_ma"],
            }
            fwd = _forward_returns(df, as_of)
            for n in FORWARD_WINDOWS:
                row[f"fwd_ret_{n}d"] = fwd[n]
            rows.append(row)
    finally:
        _local.code = None
    return rows


def _stats(group: pd.DataFrame) -> str:
    parts = []
    for n in FORWARD_WINDOWS:
        valid = group[f"fwd_ret_{n}d"].dropna()
        if valid.empty:
            parts.append(f"{n}日 無資料")
        else:
            parts.append(f"{n}日 {round(valid.mean() * 100, 2):+.2f}%／跌"
                          f"{round((valid < 0).mean() * 100, 1)}%")
    return "　".join(parts)


def _print_by_regime(label: str, group: pd.DataFrame, indent: str = "  ") -> None:
    if group.empty:
        print(f"{indent}{label}：0筆")
        return
    print(f"{indent}{label}：合計{len(group)}筆（{group['code'].nunique()}檔）")
    for regime in REGIMES:
        sub = group[group["regime"] == regime]
        if sub.empty:
            print(f"{indent}  [{regime}] 0筆")
            continue
        print(f"{indent}  [{regime}] {len(sub)}筆（{sub['code'].nunique()}檔）　{_stats(sub)}")


def run(api_token: str, months: int, limit: int = None) -> None:
    watchlist = wide_watchlist()
    if limit:
        watchlist = watchlist[:limit]

    print(f"抓取日線（{len(watchlist)}檔／{months}個月）…")
    fetched, errors = {}, {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        futures = [executor.submit(_fetch_one, n, c, m, api_token, months)
                   for n, c, m in watchlist]
        for future in concurrent.futures.as_completed(futures):
            code, payload, err = future.result()
            if err:
                errors[code] = err
                continue
            fetched[code] = payload
    for code, err in errors.items():
        print(f"⚠️ {code}：{err}")
    if not fetched:
        print("沒有任何可用資料，中止。")
        return

    regime_df = market_regime(api_token, months)
    counts = regime_df["regime"].value_counts().to_dict()
    print(f"大盤環境（{months}個月，共{len(regime_df)}個交易日）：{counts}\n")

    base_rows = []
    for code, (name, df, start_str) in fetched.items():
        base_rows += _baseline_rows(name, code, df, start_str)
    base_df = pd.DataFrame(base_rows).merge(regime_df, on="date", how="inner")

    print(f"股票池{len(fetched)}檔，回測交易日合計{len(base_df)}筆")
    _print_by_regime("baseline（全部交易日）", base_df, indent="")
    print()

    cfg = RULES["indicators"]["platform_reject_ma_confirm"]
    original = (cfg["confirm_ma"], cfg["lookback_bars"])
    try:
        for ma_col in CONFIRM_MA_GRID:
            for lookback in LOOKBACK_GRID:
                cfg["confirm_ma"] = ma_col
                cfg["lookback_bars"] = lookback
                rows = []
                for code, (name, df, start_str) in fetched.items():
                    rows += _event_rows(name, code, df, start_str)
                flag = " ★目前yaml預設" if (ma_col, lookback) == original else ""
                header = f"=== confirm_ma={ma_col}　lookback_bars={lookback}{flag} ==="
                print(header)
                if not rows:
                    print("  第一階段0筆\n")
                    continue
                ev = pd.DataFrame(rows).merge(regime_df, on="date", how="inner")
                _print_by_regime("①第一階段成立（＝只看平台，不管均線）", ev)
                _print_by_regime("　├ 其中第二階段尚未確認", ev[~ev["confirmed"]])
                _print_by_regime("　└ ②第一＋第二階段確認（加均線確認）",
                                  ev[ev["confirmed"]])
                _print_by_regime("　　（參考）其中「均線本來就未站上」",
                                  ev[ev["never_above_ma"]])
                print()
    finally:
        cfg["confirm_ma"], cfg["lookback_bars"] = original

    print("讀法：")
    print("  ①是「只看平台」，②是「平台＋均線跌破確認」。要讓第二階段站得住腳，")
    print("  ②必須在**同環境**下比①更偏空（下跌比例更高／平均報酬更差），而且")
    print("  樣本數還夠看（<30筆一律當不可信）。若②只是把①切小、方向沒更強，")
    print("  就代表均線確認沒有加資訊，該照實寫進yaml註解、不要靠調參數湊。")
    print("  ⚠️ 36個月若整段偏多（看baseline），所有分組都會被墊高，要跟同環境的")
    print("  baseline比，不要跟絕對值0%比。")


if __name__ == "__main__":
    token = (sys.argv[1] if len(sys.argv) > 1 else "") or os.environ.get("FINMIND_TOKEN", "")
    months_arg = int(sys.argv[2]) if len(sys.argv) > 2 else BACKTEST_MONTHS_DEFAULT
    limit_arg = int(sys.argv[3]) if len(sys.argv) > 3 else None
    run(token, months_arg, limit_arg)

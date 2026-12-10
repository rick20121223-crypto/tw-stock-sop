"""
把 2026-12-10 兩支回測的分組再按「大盤多空環境」切一次。

為什麼要這支：那兩支回測（test_kd365_divergence_ma_gate.py 24個月、
test_limit_up_reversal_backtest.py 36個月）的樣本都是多頭——baseline 20日
平均報酬 +3.93% 與 +3.06%、下跌比例都只有45~48%，於是幾乎所有分組都「比
baseline好」。在上漲漂移的市場裡，任何「減碼」建議看起來都會像錯的，因為
減碼在多頭本來就少賺。要判斷那些減碼建議（曝險梯的50%那一階、漲停打開的
提示）該不該留，必須看它們在**空頭段**的表現。

做法刻意「不重寫條件」：直接 import 那兩支的 _analyze_one()，拿回同一份
逐日事件，只多做一件事——按大盤環境貼標籤再重新分組。條件定義永遠只有
一份，避免規則來源分裂（跟 crash_definition 註解裡「組合既有偵測」同一個
原則）。

大盤環境用 repo 自己的結構偏空定義（＝key_ma_down_veto 套在指數上）：
  空頭段：大盤收盤 < MA35 且 MA35 下彎
  多頭段：大盤收盤 >= MA35 且 MA35 上揚
  中性：其餘（含走平、以及價格與斜率不同向）
⚠️ 斜率用「MA35 vs 3根前的MA35」直接比大小，是 ma_slope() 的簡化版（沒有
那個相對門檻），跟 test_min60_warning_zone_backtest.py 的近似做法一致。

預設48個月，為的是把2022年那段空頭納進來（24/36個月的窗口都抓不到）。
跑完整份會很久（KD365那支每個交易日都要跑一次完整的evaluate_timeframe），
建議丟背景跑。

用法（日線走FinMind免費額度，token可留空）：
    python3 test_exposure_signals_bear_regime.py [FinMind_Token] [月數=48] [檔數上限]
"""
import concurrent.futures
import os
import sys
from datetime import date, timedelta

import pandas as pd

from backtest_signal_log import FORWARD_WINDOWS
from historical_backtest import WARMUP_CALENDAR_DAYS
from stock_core import get_stock_data, run_all_indicators
from test_volume_bear_confirm_ma_gate_wide import wide_watchlist

import test_kd365_divergence_ma_gate as kd_bt
import test_limit_up_reversal_backtest as lu_bt

MONTHS_DEFAULT = 48
SLOPE_LOOKBACK = 3


def market_regime(api_token: str, months: int) -> pd.DataFrame:
    """回傳 date -> regime（空頭／多頭／中性）。"""
    today = date.today()
    start = today - timedelta(days=months * 30)
    fetch_start = (start - timedelta(days=WARMUP_CALENDAR_DAYS)).strftime("%Y-%m-%d")
    df = get_stock_data("TAIEX", "INDEX", fetch_start, str(today), api_token)
    if df.empty:
        raise RuntimeError("抓不到大盤(TAIEX)資料，無法判斷多空環境")
    df = run_all_indicators(df, "日").sort_values("date").reset_index(drop=True)
    df["date"] = df["date"].astype(str)

    ma35 = df["MA35"]
    falling = ma35 < ma35.shift(SLOPE_LOOKBACK)
    rising = ma35 > ma35.shift(SLOPE_LOOKBACK)
    below = df["close"] < ma35
    regime = pd.Series("中性", index=df.index)
    regime[below & falling] = "空頭"
    regime[(~below) & rising] = "多頭"
    out = pd.DataFrame({"date": df["date"], "regime": regime})
    return out[ma35.notna()].reset_index(drop=True)


def _collect(analyze_fn, watchlist, api_token, months, unpack_events=None):
    frames, errors = [], {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        futures = [executor.submit(analyze_fn, n, c, m, api_token, months)
                   for n, c, m in watchlist]
        for future in concurrent.futures.as_completed(futures):
            code, payload, err = future.result()
            if err:
                errors[code] = err
                continue
            df = unpack_events(payload) if unpack_events else payload
            if df is not None and not df.empty:
                frames.append(df)
    for code, err in errors.items():
        print(f"⚠️ {code}：{err}")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _print_by_regime(label: str, group: pd.DataFrame) -> None:
    if group.empty:
        print(f"{label}：0筆")
        return
    print(f"{label}：")
    for regime in ("空頭", "中性", "多頭"):
        sub = group[group["regime"] == regime]
        if sub.empty:
            print(f"  [{regime}] 0筆")
            continue
        parts = []
        for n in FORWARD_WINDOWS:
            valid = sub[f"fwd_ret_{n}d"].dropna()
            if valid.empty:
                parts.append(f"{n}日 無資料")
            else:
                parts.append(f"{n}日 {round(valid.mean() * 100, 2)}%／跌{round((valid < 0).mean() * 100, 1)}%")
        print(f"  [{regime}] {len(sub)}筆（{sub['code'].nunique()}檔）　" + "　".join(parts))


if __name__ == "__main__":
    token = (sys.argv[1] if len(sys.argv) > 1 else "") or os.environ.get("FINMIND_TOKEN", "")
    months = int(sys.argv[2]) if len(sys.argv) > 2 else MONTHS_DEFAULT
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else None

    regime_df = market_regime(token, months)
    counts = regime_df["regime"].value_counts().to_dict()
    print(f"大盤環境（{months}個月，共{len(regime_df)}個交易日）：{counts}\n")
    if counts.get("空頭", 0) < 60:
        print("⚠️ 空頭段的交易日太少，這份對照的結論會很弱，考慮把月數再拉長。\n")

    watchlist = wide_watchlist()
    if limit:
        watchlist = watchlist[:limit]

    print("=== 漲停打開（limit_up_reversal）按大盤環境切 ===")
    lu = _collect(lu_bt._analyze_one, watchlist, token, months,
                  unpack_events=lambda payload: payload[0])
    if not lu.empty:
        lu = lu.merge(regime_df, on="date", how="inner")
        _print_by_regime("①漲停鎖死", lu[lu["locked"]])
        _print_by_regime("②漲停打開（全部）", lu[lu["opened"]])
        _print_by_regime("③打開又跌破今開", lu[lu["opened"] & lu["broke_open"]])
        _print_by_regime("④③＋生死線壓制（目前第二級的觸發條件）",
                         lu[lu["opened"] & lu["broke_open"] & lu["key_ma_presses"]])
    print()

    print("=== 曝險梯50%那一階（KD365頂背離等）按大盤環境切 ===")
    print("（這段每個交易日都要跑一次完整的evaluate_timeframe，會很久）")
    kd = _collect(kd_bt._analyze_one, watchlist, token, months)
    if not kd.empty:
        kd = kd.merge(regime_df, on="date", how="inner")
        exp50 = kd[kd["exposure"] == 50]
        _print_by_regime("baseline（全部交易日）", kd)
        _print_by_regime("曝險降到50%（不分原因）", exp50)
        _print_by_regime("★純KD365頂背離觸發的50%",
                         exp50[exp50["kd_div"] & ~exp50["kd_cross_down"] & ~exp50["macd_div"]])
        _print_by_regime("對照：KD死叉觸發", exp50[exp50["kd_cross_down"]])
        _print_by_regime("對照：MACD頂背離觸發",
                         exp50[exp50["macd_div"] & ~exp50["kd_div"] & ~exp50["kd_cross_down"]])

    print()
    print("讀法：關鍵只有一個問題——那些減碼建議在**空頭段**裡有沒有比同一段的")
    print("baseline更偏空。若空頭段也沒有，那就不是「多頭樣本害它看起來沒用」，")
    print("而是整個50%階該重新設計；若空頭段明顯有，那現狀該保留，多頭段看起來")
    print("沒用只是減碼在多頭本來就少賺。")

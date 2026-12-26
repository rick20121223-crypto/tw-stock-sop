"""回測「CCI 示警改到日線」這件事（sop_rules.yaml 的
indicators.cci.daily_alert_enabled，2026-12-26 聯合課程但丁老師現場校準
指標時說「CCI 參數統一 12，**且日線週期較準，60 分線較看不出來**」）。

要回答的問題只有一個：**日線的 CCI 折返示警，後續真的偏空嗎？**
CCI 示警在程式裡的作用是把結論降級成觀望（watch_rules.
cci_exit_alert_downgrade），所以它必須是偏空訊號才有存在價值——
主要看「下跌比例」比無條件基準高多少，不是看平均報酬。

四組對照（都在**日線**上量，彼此可以並排）：
  baseline       無條件基準（隨便哪天）
  bear_foldback  由 +100 之上折返跌破 +100（就是會觸發降級的那個條件）
  bull_foldback  由 -100 之下折返站上 -100（多方側，目前只附 caveat 不降級）
  confirm_1      bear_foldback 但 confirm_bars=1（2026-10-08 之前的舊行為）
confirm_1 那組是為了回答另一個懸著的問題：confirm_bars=3 是在 period=14
下用 60 分 K 驗的（見 indicators.cci 註解），period 改 12、週期改日線之後
還適不適用，沒人驗過。

⚠️ 這支**不會**自己改預設值。跑完要照 kd365_divergence_triggers_50 那次的
流程：數字寫進 sop_rules.yaml 的註解，由使用者決定要不要把
daily_alert_enabled 打開。拆掉或新增一道會改結論的防線，證據門檻要比
「課程講了」更高。

條件判定直接呼叫 sop_decision._step5b_cci()（逐日只餵「當天為止」的資料），
不在這裡另寫一套，避免回測跟線上規則對不上。開關與 confirm_bars 用直接改
RULES 的方式切換，所以**訊號判定一定要單執行緒**（抓資料才平行）——
比照 test_open_reversal_caveat_backtest.py 踩過的那個坑。

用法（在專案資料夾內執行）：
    python3 test_cci_daily_alert_backtest.py [FinMind_Token] [回測月數=24]
"""
import concurrent.futures
import os
import sys
from datetime import date, timedelta

import pandas as pd

from backtest_signal_log import FORWARD_WINDOWS, _forward_returns
from historical_backtest import WARMUP_CALENDAR_DAYS
from sop_decision import RULES, _step5b_cci
from stock_core import STOCK_NAME_MAP, get_stock_data, run_all_indicators, unique_watchlist

BACKTEST_MONTHS_DEFAULT = 24
MIN_TRUSTWORTHY_EVENTS = 30   # 任一天期樣本數低於此值 → 明講「不可信」


def _cci_series(df_day: pd.DataFrame) -> tuple:
    """逐日在**日線**上呼叫 _step5b_cci()，回傳 (空方折返, 多方折返) 兩個
    bool Series。

    怎麼分辨多空：_step5b_cci 回傳的 (alert, bias) 裡，空方折返是
    (True, -1.0)、多方折返是 (False, +1.0)、都沒有是 (False, 0.0)。
    用回傳值分，不要去 parse reasons/caveats 的字串。
    """
    bear, bull = [], []
    for i in range(len(df_day)):
        window = df_day.iloc[:i + 1]
        alert, bias = _step5b_cci(window, "日", df_day.iloc[i], [], [])
        bear.append(bool(alert))
        bull.append((not alert) and bias > 0)
    return (pd.Series(bear, index=df_day.index),
            pd.Series(bull, index=df_day.index))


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
    """只抓資料＋算指標，不判訊號（判訊號要改全域 RULES，不能平行）。"""
    try:
        df_day = _load_day(code, market, api_token, backtest_months)
    except Exception as exc:  # noqa: BLE001
        return {"name": name, "code": code, "error": str(exc), "df": None}
    if df_day.empty:
        return {"name": name, "code": code, "error": "日線資料為空", "df": None}
    if "CCI" not in df_day.columns or df_day["CCI"].isna().all():
        return {"name": name, "code": code, "error": "無CCI資料", "df": None}
    return {"name": name, "code": code, "error": None, "df": df_day}


def run(api_token: str, backtest_months: int = BACKTEST_MONTHS_DEFAULT) -> list:
    watchlist = unique_watchlist(STOCK_NAME_MAP)
    fetched = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(fetch_one, name, code, market, api_token, backtest_months)
                   for name, code, market in watchlist]
        for future in concurrent.futures.as_completed(futures):
            fetched.append(future.result())

    cci_cfg = RULES["indicators"]["cci"]
    original_enabled = cci_cfg.get("daily_alert_enabled")
    original_confirm = cci_cfg.get("confirm_bars")
    backtest_start = (date.today() - timedelta(days=backtest_months * 30)).strftime("%Y-%m-%d")
    results = []
    try:
        # 整支回測都在「開關打開」的前提下量——要量的就是打開之後會發生什麼
        cci_cfg["daily_alert_enabled"] = True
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

            cci_cfg["confirm_bars"] = original_confirm
            bear, bull = _cci_series(df_day)
            cci_cfg["confirm_bars"] = 1
            bear_c1, _bull_c1 = _cci_series(df_day)

            results.append({
                "name": item["name"], "code": item["code"], "error": None,
                "baseline_events": _collect(pd.Series(True, index=df_day.index)),
                "bear_events": _collect(bear),
                "bull_events": _collect(bull),
                "bear_confirm1_events": _collect(bear_c1),
            })
    finally:
        cci_cfg["daily_alert_enabled"] = original_enabled
        cci_cfg["confirm_bars"] = original_confirm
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


if __name__ == "__main__":
    token_arg = sys.argv[1] if len(sys.argv) > 1 else ""
    api_token = token_arg or os.environ.get("FINMIND_TOKEN", "")
    months_arg = int(sys.argv[2]) if len(sys.argv) > 2 else BACKTEST_MONTHS_DEFAULT

    results = run(api_token, months_arg)
    for r in results:
        if r.get("error"):
            print(f"⚠️ {r['name']}（{r['code']}）：{r['error']}")

    ok = [r for r in results if not r.get("error")]
    confirm_bars = RULES["indicators"]["cci"].get("confirm_bars")
    period = RULES["indicators"]["cci"].get("period")
    print(f"\n=== 回測{months_arg}個月，{len(ok)}檔加總"
          f"（unique_watchlist(STOCK_NAME_MAP)，日線，CCI period={period}）===\n")
    for key, label in (
        ("bear_events", f"日線CCI空方折返（+100之上折返跌破，confirm_bars={confirm_bars}）"
                        "＝會觸發降級觀望的那個條件"),
        ("bear_confirm1_events", "同上但 confirm_bars=1（2026-10-08 之前的舊行為）"),
        ("bull_events", "日線CCI多方折返（-100之下折返站上，目前只附caveat不降級）"),
        ("baseline_events", "無條件基準（隨便哪天進場）"),
    ):
        bucket = []
        for r in ok:
            bucket.extend(r[key])
        _print_stats(label, bucket)
        print()

    print("⚠️ 判讀提醒：")
    print("  ①這是偏空訊號，要看的是**下跌比例比基準高多少**，不是平均報酬。")
    print("  ②連續交易日高度重疊，N筆不是N個獨立事件。")
    print("  ③CCI 是從股價算出來的，跟股價走弱有內建相關性，下跌比例不等於客觀命中率。")
    print("  ④這組樣本的多空環境要自己標（基準的下跌比例就是那個背景值）——")
    print("    多頭樣本裡任何偏空訊號都會看起來像錯的，見 exposure_rules 那次的教訓。")

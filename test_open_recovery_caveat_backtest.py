"""
回測「跌破今開後拉回站穩」(open_recovery_caveat) 這條caveat規則的實際預測力。

規則2026-12-12依使用者提供的課程內容新增（見 sop_rules.yaml
indicators.four_key_prices.open_recovery_caveat），是 open_reversal_caveat
的多方鏡像，目前只附加caveats、沒驗證過——這支腳本是為了決定要不要留、
要不要加量能過濾。

課程說法：「盤中跌破開盤價後迅速拉回並站穩開盤價之上…代表當天多方開始
接手」。所以理想情況應該看到觸發後報酬**優於**baseline（這是偏多訊號，跟
之前幾條偏空規則的讀法相反）。

三個要分開看的問題：
  ①這個型態本身有沒有鑑別力（vs baseline）
  ②**要不要加量能過濾**——規則刻意沒要求爆量（老師在多方這側沒提到量），
    這裡把觸發日按量能倍數切開，看高量那組是否明顯更好。若是，就該加。
  ③急殺後的情境是否特別有效——課程講這句話時的脈絡是「急殺隔天」，所以
    另外切出「前一日收黑且跌幅較大」的子集對照。

條件直接呼叫 production 的 _detect_open_recovery()，不自己再寫一套。

用法（日線走FinMind免費額度，token可留空）：
    python3 test_open_recovery_caveat_backtest.py [FinMind_Token] [回測月數=36] [檔數上限]
"""
import concurrent.futures
import os
import sys
from datetime import date, timedelta

import pandas as pd

import sop_decision as sd
from backtest_signal_log import FORWARD_WINDOWS, _forward_returns
from historical_backtest import WARMUP_CALENDAR_DAYS
from stock_core import get_stock_data, run_all_indicators
from test_volume_bear_confirm_ma_gate_wide import wide_watchlist

MONTHS_DEFAULT = 36
VOL_MA_BARS = 20


def _analyze_one(name: str, code: str, market: str, api_token: str, months: int) -> tuple:
    try:
        today = date.today()
        start = today - timedelta(days=months * 30)
        fetch_start = (start - timedelta(days=WARMUP_CALENDAR_DAYS)).strftime("%Y-%m-%d")
        df = get_stock_data(code, market, fetch_start, str(today), api_token)
        if df.empty:
            return code, None, "日線資料為空"
        df = run_all_indicators(df, "日").sort_values("date").reset_index(drop=True)
        df["date"] = df["date"].astype(str)
        start_str = start.strftime("%Y-%m-%d")

        events, baseline = [], []
        for i, as_of in enumerate(df["date"]):
            if as_of < start_str:
                continue
            fwd = _forward_returns(df, as_of)
            brow = {"code": code}
            for n in FORWARD_WINDOWS:
                brow[f"fwd_ret_{n}d"] = fwd[n]
            baseline.append(brow)

            detail = sd._detect_open_recovery(df.iloc[: i + 1], "日", df.iloc[i])
            if not detail:
                continue
            # 量能倍數（跟空方版同一個口徑：20日均量、不含當日）
            vols = df["volume"].iloc[max(0, i - VOL_MA_BARS):i]
            vol_ratio = None
            if len(vols) == VOL_MA_BARS and vols.notna().all() and vols.mean():
                vol_ratio = float(df.iloc[i]["volume"]) / float(vols.mean())
            # 前一日是否急殺（收黑且跌幅≥2%）
            prev_drop = None
            if i >= 1:
                prev = df.iloc[i - 1]
                # 2026-12-12修：原本沒擋 prev["open"]==0，三檔（7792/5347/4977）
                # 因此整檔以 "float division by zero" 靜默失敗、資料被丟掉。
                if pd.notna(prev["close"]) and pd.notna(prev["open"]) and prev["open"]:
                    prev_drop = float(prev["close"]) / float(prev["open"]) - 1

            row = {"name": name, "code": code, "date": as_of,
                   "dip_pct": (detail["open"] - detail["low"]) / detail["open"],
                   "vol_ratio": vol_ratio, "prev_drop": prev_drop}
            for n in FORWARD_WINDOWS:
                row[f"fwd_ret_{n}d"] = fwd[n]
            events.append(row)
        return code, (pd.DataFrame(events), pd.DataFrame(baseline)), None
    except Exception as exc:  # noqa: BLE001
        return code, None, str(exc)


def _print_group(label: str, group: pd.DataFrame) -> None:
    if group.empty:
        print(f"{label}：0筆")
        return
    print(f"{label}：{len(group)}筆（{group['code'].nunique()}檔）")
    for n in FORWARD_WINDOWS:
        valid = group[f"fwd_ret_{n}d"].dropna()
        if valid.empty:
            continue
        print(f"  之後{n}日：平均報酬 {round(valid.mean() * 100, 2)}%　"
              f"上漲比例 {round((valid > 0).mean() * 100, 1)}%")


if __name__ == "__main__":
    token = (sys.argv[1] if len(sys.argv) > 1 else "") or os.environ.get("FINMIND_TOKEN", "")
    months = int(sys.argv[2]) if len(sys.argv) > 2 else MONTHS_DEFAULT
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else None

    watchlist = wide_watchlist()
    if limit:
        watchlist = watchlist[:limit]

    evs, bases, errors = [], [], {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        futures = [executor.submit(_analyze_one, n, c, m, token, months)
                   for n, c, m in watchlist]
        for future in concurrent.futures.as_completed(futures):
            code, payload, err = future.result()
            if err:
                errors[code] = err
                continue
            ev, base = payload
            if not ev.empty:
                evs.append(ev)
            if not base.empty:
                bases.append(base)
    for code, err in errors.items():
        print(f"⚠️ {code}：{err}")
    if not evs:
        print("沒有抓到任何觸發日。")
        sys.exit(0)

    ev = pd.concat(evs, ignore_index=True)
    base = pd.concat(bases, ignore_index=True)
    print(f"\n回測{months}個月，{base['code'].nunique()}檔，"
          f"共{len(base)}個交易日；觸發{len(ev)}天（{len(ev)/len(base):.1%}）\n")
    print("⚠️ 這是**偏多**訊號，讀法跟之前幾條偏空規則相反：要看觸發後報酬")
    print("   是否**優於**baseline、上漲比例是否更高。\n")

    _print_group("baseline（全部交易日）", base)
    print()
    _print_group("①觸發日（全部）", ev)
    print()
    print("②量能切開（判斷要不要加量能過濾）：")
    with_vol = ev[ev["vol_ratio"].notna()]
    _print_group("  量≥1.5倍20日均量", with_vol[with_vol["vol_ratio"] >= 1.5])
    print()
    _print_group("  量<1.5倍", with_vol[with_vol["vol_ratio"] < 1.5])
    print()
    print("③急殺後的情境（課程講這句話的脈絡）：")
    with_prev = ev[ev["prev_drop"].notna()]
    _print_group("  前一日收黑且跌幅≥2%", with_prev[with_prev["prev_drop"] <= -0.02])
    print()
    _print_group("  其餘（非急殺後）", with_prev[with_prev["prev_drop"] > -0.02])
    print()
    print("判讀標準：①若觸發日跟baseline差不多，這條沒有鑑別力、該拿掉；")
    print("②若高量那組明顯更好，就該加量能過濾（規則目前刻意不要求爆量）；")
    print("③若只有急殺後那組有效，就該把「前一日急殺」加進觸發條件——那正是")
    print("   課程講這句話的脈絡，無條件套用可能是過度推廣。")

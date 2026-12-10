"""
測試「KD(36,5,5) 頂背離單獨出現就把建議曝險砍到50%」要不要補上均線同步的
閘門。

背景（2026-12-10）：sop_decision.py 的曝險梯有這一行——

    elif caution_only or leading_indicator_exit_alert or kd365_cross_down \\
            or kd365_bearish_divergence:
        suggested_exposure = 50

只要 KD(36,5,5) 出現頂背離，建議曝險就從100%/70%掉到50%，不看均線斜率、
不看量能。而隔壁對 MACD 頂背離的要求嚴格得多：sell_rules.
volume_bear_confirm_requires_ma_sync=true，MACD頂背離要「+OBV同步走壞+均線
同步偏空」才算全賣確認，少了均線同步就降級成只減碼50%。同一個「頂背離」
概念兩套標準，而且 MACD 那道閘門是踩過坑（2368金像電2026-10-02判賣出、隔
一個交易日鎖漲停）後用60檔/36個月/138筆事件回測才加上的；KD365這條沒有
經過那個過程。

要回答的問題：KD365頂背離「單獨」出現時，之後真的偏弱嗎？如果偏弱程度跟
baseline差不多，就該補閘門（例如要求生死線同步下彎）才降曝險。

做法：用 historical_backtest.py 的 rolling 做法——每天把日線序列切到那天
為止，丟進**真正的** evaluate_timeframe()，讀它算出來的 suggested_exposure
與 reasons。刻意不重建一份判讀邏輯（test_volume_bear_confirm_ma_gate.py
那種做法已經踩過「production改了、重建版沒跟上就TypeError」的坑）。

⚠️ 一個已知的近似：production 那道 MACD 閘門用的是 ma_bias<0，而 ma_bias
是多個 step 加總出來的（而且還在增加規則），要在這裡重算就會重蹈重建版
的維護問題。所以本腳本的閘門候選改用可以直接從序列算出來、而且就是老師
說的那個概念的「生死線MA35斜率下彎」。兩者不完全等價，結論要照這個定義讀。

用法（在專案資料夾內執行，日線走FinMind免費額度，token可留空）：
    python3 test_kd365_divergence_ma_gate.py [FinMind_Token] [回測月數=24] [檔數上限]
"""
import concurrent.futures
import os
import sys
from datetime import date, timedelta

import pandas as pd

from backtest_signal_log import FORWARD_WINDOWS, _forward_returns
from historical_backtest import WARMUP_CALENDAR_DAYS
from sop_decision import evaluate_timeframe
from stock_core import get_stock_data, ma_slope, run_all_indicators
from test_volume_bear_confirm_ma_gate_wide import wide_watchlist

BACKTEST_MONTHS_DEFAULT = 24
SLOPE_LOOKBACK = 3   # 比照 indicators.ma_slope.lookback

KD_DIV_TEXT = "KD(36,5,5) 出現頂背離跡象"
KD_CROSS_DOWN_TEXT = "KD(36,5,5) 出現死亡交叉"
MACD_DIV_TEXT = "MACD 出現頂背離跡象"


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
        if "K365" not in df.columns:
            return code, None, "缺K365欄位"

        start_str = start.strftime("%Y-%m-%d")
        rows = []
        for i, as_of in enumerate(df["date"]):
            if as_of < start_str:
                continue
            day_slice = df.iloc[: i + 1]
            v = evaluate_timeframe(day_slice, "日")
            text = " ".join(v.reasons)

            latest = day_slice.iloc[-1]
            ma35 = latest.get("MA35")
            row = {
                "name": name, "code": code, "date": as_of,
                "close": float(latest["close"]),
                "exposure": v.suggested_exposure,
                "conclusion": v.conclusion,
                "kd_div": KD_DIV_TEXT in text,
                "kd_cross_down": KD_CROSS_DOWN_TEXT in text,
                "macd_div": MACD_DIV_TEXT in text,
                "ma35_down": ma_slope(day_slice, "MA35", lookback=SLOPE_LOOKBACK) == "下彎",
                "above_ma35": bool(pd.notna(ma35) and latest["close"] >= ma35),
            }
            fwd = _forward_returns(df, as_of)
            for n in FORWARD_WINDOWS:
                row[f"fwd_ret_{n}d"] = fwd[n]
            rows.append(row)
        return code, pd.DataFrame(rows), None
    except Exception as exc:  # noqa: BLE001
        return code, None, str(exc)


def run(api_token: str, months: int, limit: int = None) -> pd.DataFrame:
    watchlist = wide_watchlist()
    if limit:
        watchlist = watchlist[:limit]
    frames, errors = [], {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        futures = [executor.submit(_analyze_one, n, c, m, api_token, months)
                   for n, c, m in watchlist]
        for future in concurrent.futures.as_completed(futures):
            code, df, err = future.result()
            if err:
                errors[code] = err
            elif df is not None and not df.empty:
                frames.append(df)
    for code, err in errors.items():
        print(f"⚠️ {code}：{err}")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _stats(group: pd.DataFrame) -> dict:
    out = {"筆數": len(group), "股票數": group["code"].nunique() if len(group) else 0}
    for n in FORWARD_WINDOWS:
        valid = group[f"fwd_ret_{n}d"].dropna()
        out[f"{n}日_平均報酬%"] = round(valid.mean() * 100, 3) if len(valid) else None
        out[f"{n}日_下跌比例%"] = round((valid < 0).mean() * 100, 1) if len(valid) else None
    return out


def _print_group(label: str, group: pd.DataFrame) -> None:
    if group.empty:
        print(f"{label}：0筆")
        return
    s = _stats(group)
    print(f"{label}：{s['筆數']}筆（{s['股票數']}檔）")
    for n in FORWARD_WINDOWS:
        print(f"  之後{n}日：平均報酬 {s[f'{n}日_平均報酬%']}%　下跌比例 {s[f'{n}日_下跌比例%']}%")


if __name__ == "__main__":
    token = (sys.argv[1] if len(sys.argv) > 1 else "") or os.environ.get("FINMIND_TOKEN", "")
    months = int(sys.argv[2]) if len(sys.argv) > 2 else BACKTEST_MONTHS_DEFAULT
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else None

    df = run(token, months, limit)
    if df.empty:
        print("沒有算出任何資料。")
        sys.exit(0)

    print(f"\n回測{months}個月，{df['code'].nunique()}檔，共{len(df)}個交易日樣本\n")

    # 「純KD365頂背離」＝曝險被降到50、而且50是由頂背離觸發的（同一天沒有
    # KD死叉、也沒有MACD頂背離，否則分不出是哪一個把曝險拉下來的）。
    exp50 = df[df["exposure"] == 50]
    pure_div = exp50[exp50["kd_div"] & ~exp50["kd_cross_down"] & ~exp50["macd_div"]]

    _print_group("baseline（全部交易日）", df)
    print()
    _print_group("曝險被降到50%（不分原因）", exp50)
    print()
    _print_group("★純KD365頂背離觸發的50%（無KD死叉、無MACD頂背離）", pure_div)
    print()
    _print_group("　└ 其中 生死線MA35同步下彎（閘門會放行）", pure_div[pure_div["ma35_down"]])
    print()
    _print_group("　└ 其中 MA35未下彎（閘門會擋掉，改不降曝險）", pure_div[~pure_div["ma35_down"]])
    print()
    _print_group("對照：KD死叉觸發的50%", exp50[exp50["kd_cross_down"]])
    print()
    _print_group("對照：MACD頂背離觸發的50%（caution_only）",
                 exp50[exp50["macd_div"] & ~exp50["kd_div"] & ~exp50["kd_cross_down"]])
    print()
    print("讀法：曝險降到50%是偏空的部位建議，所以「純KD365頂背離」那組應該要比")
    print("baseline更差（下跌比例更高）才算有鑑別力。如果差不多，就該補閘門；而且")
    print("要比較「MA35同步下彎」與「MA35未下彎」兩組——若鑑別力幾乎全部來自前者，")
    print("那就是閘門該加的直接證據（未下彎那組等於在沒有依據的情況下砍半部位）。")

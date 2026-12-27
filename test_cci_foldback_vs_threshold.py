"""CCI：現行「突破±100後折返」vs 老師的「只看折返」，並比 60分 與 日線。

使用者 2026-12-27 明確指出：**老師從沒說過 ±100 折返，只看折返**。
±100 是本程式自己加的門檻（indicators.cci.signal_threshold=100），而老師說
極端盤會「無限鈍化」（一直停在 -100/-200 以下繼續殺），所以不該套固定數值。

2026-12-26 課程另外講了週期：「CCI 參數統一 12，**且日線週期較準，60 分線
較看不出來**」。而程式的 applicable_timeframes 是 ["60分","5分"]——正好只用在
老師說看不出來的週期上。

所以這支同時比兩個維度：
  判法：① 現行（突破±100後折返，confirm_bars=3）vs ② 老師（只看折返）
  週期：60分 vs 日線

日線資料從 60分 封存檔**聚合**而來（同一交易日的 K 棒併成一根 OHLCV），
不需要任何 API。⚠️ 代價是只有約 236 個交易日，長天期均線算不出來——但這支
只測 CCI(12)，12 根就夠。

「折返」＝CCI 線自己的方向轉折（ma_slope 三態由下彎/走平轉上揚，或反向），
跟 2026-12-27 釐清的 MTM「勾頭」同一個定義。

用法：python3 test_cci_foldback_vs_threshold.py
"""
import glob

import pandas as pd

import sop_decision as sd
from stock_core import ma_slope, run_all_indicators

MIN_BARS = {"60分": 300, "日": 40}
FORWARD = {"60分": (1, 2, 4, 10), "日": (1, 2, 5, 10)}
MIN_TRUSTWORTHY = 30


def _daily_from_intraday(g: pd.DataFrame) -> pd.DataFrame:
    """同一交易日的分K併成一根日K。date 取當天第一根的日期部分。"""
    g = g.copy()
    g["day"] = g["date"].astype(str).str[:10]
    agg = g.groupby("day", sort=True).agg(
        open=("open", "first"), max=("max", "max"), min=("min", "min"),
        close=("close", "last"), volume=("volume", "sum"))
    agg = agg.reset_index().rename(columns={"day": "date"})
    return agg


def _turns(df: pd.DataFrame, col: str, lb: int):
    st = [ma_slope(df.iloc[:i + 1], col, lookback=lb) if i >= lb else None
          for i in range(len(df))]
    st = pd.Series(st, index=df.index)
    prev = st.shift(1)
    return (((st == "上揚") & prev.isin(["下彎", "走平"])).fillna(False),
            ((st == "下彎") & prev.isin(["上揚", "走平"])).fillna(False))


def _stats(label: str, rows: list, fwd, bull=True) -> None:
    d = pd.DataFrame(rows)
    print(f"--- {label}（{len(rows)} 筆）---")
    for n in fwd:
        v = d[f"f{n}"].dropna() if len(d) else pd.Series(dtype=float)
        if not len(v):
            print(f"  {n}根後：無資料")
            continue
        key = (v > 0).mean() * 100 if bull else (v < 0).mean() * 100
        warn = "　⚠️樣本<30" if len(v) < MIN_TRUSTWORTHY else ""
        print(f"  {n}根後：{'上漲' if bull else '下跌'}比例 {key:5.1f}%"
              f"　平均 {v.mean() * 100:+6.2f}%　中位數 {v.median() * 100:+6.2f}%"
              f"　(n={len(v)}){warn}")


def run_tf(tf: str, frames: dict) -> dict:
    lb = sd.RULES["indicators"]["ma_slope"]["lookback"]
    cci_cfg = sd.RULES["indicators"]["cci"]
    fwd = FORWARD[tf]
    out = {k: [] for k in ("cur_bear", "turn_up", "turn_dn", "base")}
    codes = 0
    for code, df in frames.items():
        if len(df) < MIN_BARS[tf]:
            continue
        codes += 1
        up, dn = _turns(df, "CCI", lb)

        def f(i, df=df):
            return {f"f{n}": (df.loc[i + n, "close"] / df.loc[i, "close"] - 1.0)
                    if i + n < len(df) else None for n in fwd}

        for i in range(MIN_BARS[tf], len(df)):
            out["base"].append(f(i))
            if up.iloc[i]:
                out["turn_up"].append(f(i))
            if dn.iloc[i]:
                out["turn_dn"].append(f(i))
            # 現行規則：直接呼叫真正的 _step5b_cci，不重寫條件
            alert, _bias = sd._step5b_cci(df.iloc[:i + 1], tf, df.iloc[i], [], [])
            if alert:
                out["cur_bear"].append(f(i))
    out["codes"] = codes
    return out


if __name__ == "__main__":
    allrows = pd.concat([pd.read_csv(p) for p in sorted(glob.glob("data/intraday_60/*.csv.gz"))],
                        ignore_index=True)
    min_src = min(MIN_BARS["60分"], 300)
    f60, fday = {}, {}
    for code, g in allrows.groupby(allrows["code"].astype(str)):
        g = g.sort_values("date").reset_index(drop=True)
        if len(g) < min_src:
            continue
        f60[code] = run_all_indicators(g, "60分")
        fday[code] = run_all_indicators(_daily_from_intraday(g), "日")

    cci_cfg = sd.RULES["indicators"]["cci"]
    original = cci_cfg.get("daily_alert_enabled")
    try:
        for tf, frames in (("60分", f60), ("日", fday)):
            cci_cfg["daily_alert_enabled"] = (tf == "日")
            r = run_tf(tf, frames)
            print(f"\n{'=' * 64}\n【{tf}】標的 {r['codes']} 檔\n")
            _stats(f"① 現行規則：突破±100後折返（confirm_bars={cci_cfg['confirm_bars']}）",
                   r["cur_bear"], FORWARD[tf], bull=False)
            print()
            _stats("② 老師：只看折返（向下）", r["turn_dn"], FORWARD[tf], bull=False)
            print()
            _stats("③ 老師：只看折返（向上）", r["turn_up"], FORWARD[tf], bull=True)
            print()
            _stats("④ 基準（空方視角）", r["base"], FORWARD[tf], bull=False)
            print()
            _stats("④ 基準（多方視角）", r["base"], FORWARD[tf], bull=True)
    finally:
        cci_cfg["daily_alert_enabled"] = original

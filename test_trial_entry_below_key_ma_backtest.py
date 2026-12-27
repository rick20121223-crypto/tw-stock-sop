"""試單規則（entry_rules.trial.allow_below_key_ma）的回測。

這條規則 2026-12-27 在**沒有回測**的情況下依使用者指示上線（來源：2026-12-26
課程嘉澤案例）。這支補上驗證。

資料來源刻意用 data/intraday_60/ 的本機封存檔，**不需要任何 API**——
60分線本來就是這條規則的主戰場，而封存檔就是 60分K。

加速：_trial_entry_override() 的必要條件是 key_ma_down_veto（生死線下彎 AND
收盤跌破它），所以只有符合那個前提的 K 棒才可能觸發。先用便宜的條件預篩，
再對那些棒子跑完整 evaluate_timeframe。這是規則本身的必要條件，不是近似。

三組對照：
  ①試單買進訊號
  ②所有「生死線下彎且跌破」的K棒 ← 試單的**母體**，才是對的比較基準
  ③無條件基準
②比③重要：試單只在空頭結構裡出手，拿它跟「隨便哪一根」比會低估它；
要問的是「在同樣這些糟糕的位置裡，試單規則有沒有挑出比較好的那些」。

⚠️ 封存檔只涵蓋 2026 年（空頭段），左側進場在那段被懲罰最兇，單一市場階段。

用法（在專案資料夾內執行，不需要API）：
    python3 test_trial_entry_below_key_ma_backtest.py
"""
import glob

import pandas as pd

import sop_decision as sd
from stock_core import KEY_MA, ma_slope, run_all_indicators

FORWARD_BARS = (1, 2, 4, 10, 20)
MIN_BARS = 300
MIN_TRUSTWORTHY = 30


def _stats(label: str, rows: list) -> None:
    d = pd.DataFrame(rows)
    print(f"--- {label}（{len(rows)} 筆）---")
    for n in FORWARD_BARS:
        v = d[f"f{n}"].dropna() if len(d) else pd.Series(dtype=float)
        if not len(v):
            print(f"  {n}根後：無資料")
            continue
        warn = "　⚠️樣本<30" if len(v) < MIN_TRUSTWORTHY else ""
        print(f"  {n}根後：上漲比例 {(v > 0).mean() * 100:5.1f}%"
              f"　平均 {v.mean() * 100:+6.2f}%"
              f"　中位數 {v.median() * 100:+6.2f}%　(n={len(v)}){warn}")


def run() -> dict:
    key = KEY_MA["60分"]
    lb = sd.RULES["indicators"]["ma_slope"]["lookback"]
    allrows = pd.concat([pd.read_csv(p) for p in sorted(glob.glob("data/intraday_60/*.csv.gz"))],
                        ignore_index=True)
    out = {"trial": [], "veto_bars": [], "base": []}
    codes = 0
    for code, g in allrows.groupby(allrows["code"].astype(str)):
        g = g.sort_values("date").reset_index(drop=True)
        if len(g) < MIN_BARS:
            continue
        df = run_all_indicators(g, "60分")
        codes += 1

        def fwd(i, df=df):
            return {f"f{n}": (df.loc[i + n, "close"] / df.loc[i, "close"] - 1.0)
                    if i + n < len(df) else None for n in FORWARD_BARS}

        for i in range(MIN_BARS, len(df)):
            out["base"].append(fwd(i))
            if pd.isna(df.loc[i, key]) or df.loc[i, "close"] >= df.loc[i, key]:
                continue
            if ma_slope(df.iloc[:i + 1], key, lookback=lb) != "下彎":
                continue
            out["veto_bars"].append(fwd(i))
            verdict = sd.evaluate_timeframe(df.iloc[:i + 1], "60分")
            if any("🔰 試單買進" in c for c in verdict.caveats):
                out["trial"].append(fwd(i))
        print(f"  ...{codes} 檔完成（試單訊號累計 {len(out['trial'])}）", flush=True)
    out["codes"] = codes
    return out


if __name__ == "__main__":
    r = run()
    print(f"\n標的 {r['codes']} 檔　"
          f"（allow_below_key_ma={sd.RULES['entry_rules']['trial']['allow_below_key_ma']}）\n")
    _stats("🔰 試單買進訊號", r["trial"])
    print()
    _stats("母體：所有「生死線下彎且跌破」的K棒", r["veto_bars"])
    print()
    _stats("無條件基準", r["base"])
    print("\n⚠️ 要比的是第①組 vs 第②組（同樣的壞位置裡有沒有挑出比較好的）；")
    print("   跟第③組比會低估它——試單只在空頭結構裡出手。")

"""OBV：現行「斜率上揚就加分」vs 老師的「量價比對」。

2026-12-26 聯合課程（但丁老師）講 OBV 時明確是**量價比對**：
  「如果今天有量也有價，代表買盤真實推進，自然可以作為參考；但如果看到量
   衝出來、價格卻沒創高或推不動，就代表**有人在調節先跑了**，邏輯上並不
   支持追價。」
  「若上漲過程中量能沒有大於前波高點、但價格仍能維持不破前低並慢慢墊高，
   反而比較適合用來做區間進出。」

而 sop_decision._step4_volume() 只看 `ma_slope(OBV_MA)`：上揚 → +1 分、
下彎 → -1 分，**完全不看價格有沒有跟上**。也就是說老師點名要存疑的那個情境
（量衝出來、價格沒創高），程式反而加分——方向可能是反的。

這支要回答的就一個問題：**把「OBV上揚」拆成「價格有跟上」與「價格沒跟上」
兩組，後者是不是真的比較差？** 如果是，現行的無條件加分就該改。

分組（都在 OBV_MA 上揚的前提下，那正是現在會加分的情境）：
  A 量價同步：OBV_MA上揚 且 價格創 N 根新高
  B 有量無價：OBV_MA上揚 但 價格沒創 N 根新高  ← 老師說要存疑的那組
  C 對照：OBV_MA下彎（現在會扣分的情境）
  D 無條件基準

「價格沒創高／推不動」用 **repo 既有的左側平台偵測**定義（使用者 2026-12-27
指示）：`_find_platform_support_resistance()` 找出左側平台壓力，收盤上方還有
過不去的壓力位＝推不動。這比「N 根滾動新高」更貼近老師講的「前波高點」，
而且重用既有偵測、不另寫一套（避免規則來源分裂）。

第一版用的是 20 根滾動新高，結論方向相同但那是本 repo 自己編的代理；
這一版改用平台之後才是老師講的那件事。

用法（在專案資料夾內執行，不需要API）：
    python3 test_obv_price_divergence.py
"""
import glob
import sys

import pandas as pd

from sop_decision import RULES, _find_platform_support_resistance
from stock_core import ma_slope, run_all_indicators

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
    lb = RULES["indicators"]["ma_slope"]["lookback"]
    allrows = pd.concat([pd.read_csv(p) for p in sorted(glob.glob("data/intraday_60/*.csv.gz"))],
                        ignore_index=True)
    out = {"A": [], "B": [], "C": [], "base": [], "skipped": []}
    codes = 0
    for code, g in allrows.groupby(allrows["code"].astype(str)):
        g = g.sort_values("date").reset_index(drop=True)
        if len(g) < MIN_BARS:
            continue
        df = run_all_indicators(g, "60分")
        codes += 1
        slopes = [ma_slope(df.iloc[:i + 1], "OBV_MA", lookback=lb) if i >= MIN_BARS else None
                  for i in range(len(df))]

        def fwd(i, df=df):
            return {f"f{n}": (df.loc[i + n, "close"] / df.loc[i, "close"] - 1.0)
                    if i + n < len(df) else None for n in FORWARD_BARS}

        for i in range(MIN_BARS, len(df)):
            out["base"].append(fwd(i))
            if slopes[i] == "上揚":
                # 只在 OBV 上揚時才算平台（那是 A/B 分流唯一用得到的地方），
                # 省掉逐根重跑 pivot 偵測——比照 test_open_reversal_caveat_
                # backtest.py 的做法。
                window_df = df.iloc[:i + 1]
                levels = _find_platform_support_resistance(window_df, "60分", window_df.iloc[-1])
                if levels is None:
                    out["skipped"].append(1)      # 資料不足算不出平台，不分類
                    continue
                close = df.loc[i, "close"]
                blocked = any(r > close for r, _src in levels[1])
                out["B" if blocked else "A"].append(fwd(i))
            elif slopes[i] == "下彎":
                out["C"].append(fwd(i))
        print(f"  ...{codes} 檔完成", flush=True)
    out["codes"] = codes
    return out


if __name__ == "__main__":
    r = run()
    print(f"\n標的 {r['codes']} 檔　（上方平台壓力定義「推不動」；"
          f"算不出平台而略過 {len(r['skipped'])} 根）\n")
    _stats("A 量價同步：OBV上揚 且 上方已無平台壓力（價格推得動）", r["A"])
    print()
    _stats("B 有量無價：OBV上揚 但 上方仍有平台壓力沒過 ← 老師說要存疑的那組", r["B"])
    print()
    _stats("C 對照：OBV下彎（現在會扣分）", r["C"])
    print()
    _stats("D 無條件基準", r["base"])
    print("\n⚠️ A 與 B 現在在程式裡**拿到完全一樣的 +1 分**。")
    print("   若 B 明顯比 A 差（甚至比基準差），現行的無條件加分就該改。")

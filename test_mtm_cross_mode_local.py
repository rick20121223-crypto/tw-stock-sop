"""MTM 零軸判法 vs 雙線交叉判法：用本機 60 分封存檔對照（不需要任何 API）。

為什麼要測這個：老師的 MTM 判法是「黃線（MTM）向下死叉藍線（MTM_MA）」，而
_step5_mtm 判的是「MTM 穿越**零軸**」——而且 MTM_MA 早就被 calc_mtm() 算出來
了，只被畫在個股詳細分析頁的圖上，從沒進過判讀。這不是未來的功能缺口：
_step5_mtm 驅動的 watch_rules.mtm_60m_exit_downgrade **每天都在用錯的判法**
降級結論與曝險建議。

indicators.mtm.cross_mode 這個對照開關 2026-12-10 就寫好了，但註解說「要切之前
先看 test_mtm_cross_mode_compare.py 的對照結果（需要 Fugle key）」——所以一直
沒驗。其實不需要 Fugle：data/intraday_60/ 的封存檔就是 60 分 K，本機就有。

量什麼：MTM 示警是**偏空**訊號（觸發後降級、要人先出場），所以看「示警之後
N 根 K 棒的下跌比例」比無條件基準高多少。比基準高才代表它真的在示警，不是在
製造雜訊。

⚠️ 這支**不改任何預設值**。跑完把數字寫進 sop_rules.yaml 的註解，由使用者決定
要不要把 cross_mode 切成 dual_line。

用法（在專案資料夾內執行，不需要API）：
    python3 test_mtm_cross_mode_local.py [前瞻根數，預設 4,8,16]
"""
import glob
import sys

import pandas as pd

from sop_decision import RULES, _step5_mtm
from stock_core import run_all_indicators

ARCHIVE_GLOB = "data/intraday_60/*.csv.gz"
FORWARD_BARS = (4, 8, 16)
MIN_BARS = 300          # 指標暖身：MA240 要算得出來
MIN_TRUSTWORTHY = 30


def load_by_code() -> dict:
    """封存檔是「一天一檔、裡面很多股票」，要轉成「一檔股票一條序列」。"""
    frames = []
    for path in sorted(glob.glob(ARCHIVE_GLOB)):
        frames.append(pd.read_csv(path))
    if not frames:
        return {}
    allrows = pd.concat(frames, ignore_index=True)
    out = {}
    for code, g in allrows.groupby(allrows["code"].astype(str)):
        g = g.sort_values("date").reset_index(drop=True)
        if len(g) < MIN_BARS:
            continue
        out[code] = run_all_indicators(g, "60分")
    return out


def _alerts(df: pd.DataFrame, mode: str) -> pd.Series:
    """逐根呼叫 _step5_mtm（只餵「到這根為止」的資料，沒有前視）。"""
    RULES["indicators"]["mtm"]["cross_mode"] = mode
    flags = []
    for i in range(len(df)):
        if i < MIN_BARS:
            flags.append(False)
            continue
        window = df.iloc[:i + 1]
        flags.append(bool(_step5_mtm(window, "60分", window.iloc[-1], [])))
    return pd.Series(flags, index=df.index)


def _forward(df: pd.DataFrame, idx, n: int):
    if idx + n >= len(df):
        return None
    now, later = df.loc[idx, "close"], df.loc[idx + n, "close"]
    if pd.isna(now) or pd.isna(later) or now == 0:
        return None
    return later / now - 1.0


def _stats(label: str, rows: list) -> None:
    df = pd.DataFrame(rows)
    print(f"--- {label}（共 {len(rows)} 筆）---")
    for n in FORWARD_BARS:
        col = df.get(f"fwd_{n}")
        valid = col.dropna() if col is not None else pd.Series(dtype=float)
        if not len(valid):
            print(f"  {n}根後：無資料")
            continue
        warn = "　⚠️ 樣本<30，不可信" if len(valid) < MIN_TRUSTWORTHY else ""
        print(f"  {n}根後：下跌比例 {(valid < 0).mean() * 100:5.1f}%"
              f"　平均報酬 {valid.mean() * 100:+6.2f}%　(n={len(valid)}){warn}")


def main() -> None:
    original = RULES["indicators"]["mtm"].get("cross_mode", "zero_axis")
    try:
        data = load_by_code()
        print(f"封存檔可用標的 {len(data)} 檔"
              f"（每檔至少 {MIN_BARS} 根 60分K）\n")

        buckets = {"zero_axis": [], "dual_line": [], "baseline": []}
        for code, df in data.items():
            for n in FORWARD_BARS:
                pass
            base_idx = [i for i in df.index if i >= MIN_BARS]
            for i in base_idx:
                buckets["baseline"].append({f"fwd_{n}": _forward(df, i, n) for n in FORWARD_BARS})
            for mode in ("zero_axis", "dual_line"):
                flags = _alerts(df, mode)
                for i in df.index[flags]:
                    buckets[mode].append({f"fwd_{n}": _forward(df, i, n) for n in FORWARD_BARS})

        print("MTM 翻空示警（偏空訊號 → 下跌比例要比基準高才有鑑別力）\n")
        _stats("① zero_axis（現行預設：MTM 穿越零軸）", buckets["zero_axis"])
        print()
        _stats("② dual_line（老師的判法：黃線死叉藍線）", buckets["dual_line"])
        print()
        _stats("③ 無條件基準（隨便哪一根進場）", buckets["baseline"])
        print("\n⚠️ 判讀提醒：")
        print("  ①連續K棒高度重疊，N筆不是N個獨立事件。")
        print("  ②MTM 是從股價算出來的，跟走弱有內建相關性，下跌比例不等於客觀命中率。")
        print("  ③封存檔只涵蓋 2026 年，是單一市場階段；基準的下跌比例就是這段的背景值。")
    finally:
        RULES["indicators"]["mtm"]["cross_mode"] = original


if __name__ == "__main__":
    if len(sys.argv) > 1:
        FORWARD_BARS = tuple(int(x) for x in sys.argv[1].split(","))
    main()

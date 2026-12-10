"""
測試 stock_core.ma_slope_state_series() / ma_turned_up_through_flat()
——均線「下彎 → 平緩 → 上揚」三態序列的偵測。

為什麼需要這個：ma_slope() 只比兩個點（現在 vs lookback根前），回傳三態但
**不驗證序列**，所以「剛從下彎直接跳到上揚」跟「走完三態才上揚」在它眼裡
完全一樣。而老師明確說看斜率不能只「近看」幾根就以為要翻揚，必須「遠看」
確認均線先經歷「測試 → 平緩 → 再扭上去」（見 sop_rules.yaml 的
entry_rules.ma_projection_bars 與 add_position.first_gen_ma (b)③）。

這支測試的核心就是鎖住「**能分辨兩種上揚**」這件事——那是這個函式唯一的
存在理由，其他都是周邊。

⚠️ 目前沒有任何規則呼叫這兩個函式（那兩條規則本身還是pending），所以這是
前置能力＋測試，跟補算日線/5分MA60 同一個性質。

用法（在專案資料夾內執行，不需要API）：
    python3 test_ma_slope_sequence.py
"""
import pandas as pd

from stock_core import ma_slope, ma_slope_state_series, ma_turned_up_through_flat

MA_COL = "MA5"


def _df(values):
    """直接給均線值，不經過K線計算——這裡要測的是斜率序列判定本身，
    不是均線怎麼算出來的。"""
    return pd.DataFrame({MA_COL: values})


def test_三態序列走完時回True():
    """下彎一段 → 走平一段 → 上揚一段，這是老師說「可以當真」的那種。"""
    values = ([100 - i * 2 for i in range(8)]        # 下彎
              + [84] * 6                              # 走平
              + [84 + i * 2 for i in range(1, 7)])    # 上揚
    df = _df(values)
    assert ma_slope(df, MA_COL) == "上揚", "前置：當下斜率該是上揚"
    assert ma_turned_up_through_flat(df, MA_COL, window=25) is True
    print("✅ 走完下彎→平緩→上揚時回 True")


def test_下彎直接跳上揚時回False():
    """★這條是整個函式的存在理由：ma_slope() 會說「上揚」，但它沒走過平緩段，
    正是老師說不能當真的那種V型急拉。"""
    values = ([100 - i * 2 for i in range(10)]        # 下彎
              + [82 + i * 3 for i in range(1, 8)])    # 直接上揚，中間沒走平
    df = _df(values)
    assert ma_slope(df, MA_COL) == "上揚", "ma_slope 會判上揚——這就是問題所在"
    assert ma_turned_up_through_flat(df, MA_COL, window=25) is False
    print("✅ 下彎直接跳上揚（沒走平段）時回 False——這正是 ma_slope 分不出來的")


def test_目前不是上揚一律False():
    """走平或下彎的當下，不管歷史怎麼走都還沒完成轉上。"""
    flat = _df([100 - i * 2 for i in range(8)] + [84] * 8)
    assert ma_slope(flat, MA_COL) == "走平"
    assert ma_turned_up_through_flat(flat, MA_COL, window=25) is False

    down = _df([100] * 6 + [100 - i * 2 for i in range(1, 9)])
    assert ma_slope(down, MA_COL) == "下彎"
    assert ma_turned_up_through_flat(down, MA_COL, window=25) is False
    print("✅ 當下是走平或下彎時一律回 False")


def test_一路上揚沒有下彎過也回False():
    """從頭漲到尾：有上揚、但沒有「先下彎再轉上」的轉折，不算走完三態。"""
    df = _df([100 + i * 2 for i in range(20)])
    assert ma_slope(df, MA_COL) == "上揚"
    assert ma_turned_up_through_flat(df, MA_COL, window=25) is False
    print("✅ 一路上揚（沒經歷下彎）時回 False")


def test_window_太短看不到三態():
    """「遠看」才看得出三態——window 太短會把下彎段切掉，這是刻意的行為，
    呼叫端要給足夠長的觀察窗。"""
    values = ([100 - i * 2 for i in range(8)] + [84] * 6
              + [84 + i * 2 for i in range(1, 7)])
    df = _df(values)
    assert ma_turned_up_through_flat(df, MA_COL, window=25) is True
    assert ma_turned_up_through_flat(df, MA_COL, window=8) is False
    print("✅ window 太短時看不到下彎段、正確回 False（遠看才算）")


def test_狀態序列與ma_slope在同一根K棒不矛盾():
    """門檻算法刻意跟 ma_slope() 一致，所以同一根K棒上兩者不該互相打架。"""
    values = ([100 - i * 2 for i in range(8)] + [84] * 6
              + [84 + i * 2 for i in range(1, 7)])
    df = _df(values)
    states = ma_slope_state_series(df, MA_COL)
    assert states.iloc[-1] == ma_slope(df, MA_COL), \
        f"最後一根不一致：序列={states.iloc[-1]}、ma_slope={ma_slope(df, MA_COL)}"
    print(f"✅ 最後一根K棒兩者一致（都是 {states.iloc[-1]}）")


def test_欄位不存在不要炸():
    df = _df([100, 101, 102])
    assert ma_turned_up_through_flat(df, "MA999") is False
    assert ma_slope_state_series(df, "MA999").isna().all()
    print("✅ 均線欄位不存在時回 False／全None，不拋例外")


if __name__ == "__main__":
    test_三態序列走完時回True()
    test_下彎直接跳上揚時回False()
    test_目前不是上揚一律False()
    test_一路上揚沒有下彎過也回False()
    test_window_太短看不到三態()
    test_狀態序列與ma_slope在同一根K棒不矛盾()
    test_欄位不存在不要炸()
    print()
    print("全部通過。")

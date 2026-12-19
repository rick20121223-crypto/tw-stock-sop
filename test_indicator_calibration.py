"""拿券商App顯示的數值校驗指標——離線版。

為什麼要搬成離線測試：這幾組校驗值原本只存在 backtest/validate_indicators.py
裡，那支要 FinMind token、要手動執行、不在 pytest 裡。結果就是「我們算的
MACD/KD/BBI 跟券商App對不對得上」這件事從來不會在 CI 裡被檢查——改了公式
只有人工去跑那支才會發現。這裡把三個檢查點用到的原始日K固定成 fixture
（data/indicator_fixtures/），校驗就不需要任何 API 了。

⚠️ fixture 是**未還原**日線，這是刻意的：券商App顯示的指標就是用未還原價
算的，拿還原價去對會對不上（見 backtest/data_fetch.py 開頭對兩種口徑的說明）。

容差 1%：沿用 validate_indicators.py 原本的標準。券商App的顯示值本身有四捨
五入，而且我們不知道它的暖身起點，所以不追求位元級吻合——1% 之內就足以證明
「公式與參數是對的」。

【兩筆已結案的例外】13 筆查核值裡有 2 筆超過 1%，都是 6830 的 DIF
（2026-04-23 誤差2.766%、2026-05-06 誤差1.791%）。那不是這次才發現的，是
backtest/report.py 項目1 已經完整追過並結案的殘留疑點：
  - 不是公式錯：2308 全部4個指標 0.000%~0.016% 完全吻合，6830 同兩天的
    KD365/BBI 也都在 0.004% 以內（MACD訊號線 0.5~0.8%，在門檻內但不是零）
  - 不影響回測實際使用的訊號：比對 6830 三年歷史的 MACD 死叉/金叉日期，
    未還原與還原權息兩種口徑只有4處差1個交易日，而且全部落在它自己的除權息
    日附近，這兩個查核日附近完全沒有差異
  - 原因縮小到「資料供應商之間的收盤價記錄差異」（6830 在 2026-04-23 當天
    盤中從946殺到803收盤，單日跌逾15%），沒有券商原始逐筆資料無法100%證實
所以這裡不把容差整個放寬——那會順便遮掉另外11筆的未來退步——而是把這2筆
當成「已知偏差」個別釘住，連誤差量級一起釘。它們哪天變了（不管變好變壞）
都代表有事情發生了，應該要被看到。
"""
from pathlib import Path

import pandas as pd
import pytest

from backtest.indicators import run_indicators

FIXTURE_DIR = Path(__file__).parent / "data" / "indicator_fixtures"

TOLERANCE = 0.01
# 已知偏差：(代號, 查核日, 欄位) -> 報告記錄的誤差。誤差量級本身也釘住，
# 允許 ±0.2 個百分點的浮動（容許 pandas/numpy 版本造成的末位差異）。
KNOWN_DEVIATIONS = {
    ("6830", "2026-04-23", "DIF"): 0.02766,
    ("6830", "2026-05-06", "DIF"): 0.01791,
}
DEVIATION_BAND = 0.002

# (檔名, 代號, 校驗日, {券商App顯示值})。跟 backtest/validate_indicators.py 的
# CHECKPOINTS 同一組數字，來源是使用者提供的券商App截圖。那邊保留線上版
# （可以隨時換新檢查點、順便量收斂根數），這裡是釘死在 CI 裡的離線版。
CHECKPOINTS = [
    ("6830_daily_to_2026-05-06.csv.gz", "6830", "2026-05-06",
     {"DIF": 96.37, "MACD_signal": 96.51, "K365": 82.17, "D365": 81.28, "BBI": 840.43}),
    ("6830_daily_to_2026-05-06.csv.gz", "6830", "2026-04-23",
     {"DIF": 129.13, "MACD_signal": 118.30, "K365": 88.80, "BBI": 783.56}),
    ("2308_daily_to_2026-10-13.csv.gz", "2308", "2026-10-13",
     {"DIF": 37.05, "MACD_signal": 40.54, "K365": 66.69, "D365": 70.69}),
]


def _load(filename: str) -> pd.DataFrame:
    path = FIXTURE_DIR / filename
    assert path.exists(), f"缺少 fixture {path}"
    return pd.read_csv(path)


@pytest.mark.parametrize("filename,code,check_date,expected", CHECKPOINTS,
                          ids=[f"{c[1]}@{c[2]}" for c in CHECKPOINTS])
def test_indicators_match_the_brokerage_app(filename, code, check_date, expected):
    df = run_indicators(_load(filename))
    row = df[df["date"] == check_date]
    assert not row.empty, f"fixture 裡沒有 {check_date} 這一天"

    for column, app_value in expected.items():
        ours = float(row[column].iloc[0])
        error = abs(ours - app_value) / abs(app_value)
        known = KNOWN_DEVIATIONS.get((code, check_date, column))

        if known is None:
            assert error <= TOLERANCE, (
                f"{code} {check_date} 的 {column}：我們算 {ours:.4f}、"
                f"券商App顯示 {app_value}，誤差 {error:.3%} 超過 {TOLERANCE:.0%}"
            )
        else:
            assert abs(error - known) <= DEVIATION_BAND, (
                f"{code} {check_date} 的 {column} 是 backtest/report.py 項目1 已結案的"
                f"已知偏差，記錄的誤差是 {known:.3%}，現在是 {error:.3%}。"
                "變了就代表有事情發生——可能是指標公式被改動、fixture 被換掉、"
                "或是那個殘留疑點的成因有了新線索。先去看那份報告再決定怎麼辦，"
                "不要直接改這裡的數字。"
            )


def test_every_known_deviation_is_still_being_checked():
    """已知偏差清單裡的每一筆都必須真的出現在某個檢查點裡。

    不然會變成：有人把那個檢查點從 CHECKPOINTS 拿掉，KNOWN_DEVIATIONS 卻
    留著一筆再也不會被驗證的例外，看起來像「已經處理過了」。
    """
    checked = {(code, d, col)
               for _f, code, d, expected in CHECKPOINTS for col in expected}
    for key in KNOWN_DEVIATIONS:
        assert key in checked, f"{key} 是已知偏差，但已經沒有檢查點在驗它了"


def test_most_values_pass_without_any_exception():
    """13 筆裡只有 2 筆是例外——這個比例本身要被守住。

    已知偏差是「個別釘住」的機制，不是「對不上就加進去」的逃生門。例外變多
    就代表公式真的出問題了，而逐筆看的話每一筆都會長得像「又一個資料源差異」。
    """
    total = sum(len(expected) for _f, _c, _d, expected in CHECKPOINTS)
    assert total == 13, f"檢查點數量變了（{total}），已知偏差的比例論證要重新評估"
    assert len(KNOWN_DEVIATIONS) == 2, (
        f"已知偏差變成 {len(KNOWN_DEVIATIONS)} 筆了。超過2筆就不該再用"
        "「個別釘住」處理——那是公式層級的問題，要回去查 backtest/report.py "
        "項目1 的結論還成不成立"
    )


def test_fixtures_are_unadjusted_prices():
    """fixture 必須是未還原價——還原過的話跟券商App的指標對不上，而這個測試
    會因為「對得上」而給出假的安心感。汎銓(6830) 2023~2026 有除權息，所以
    最後一根的收盤價可以用來辨別：未還原價就是券商App當天看到的那個數字。"""
    df = _load("6830_daily_to_2026-05-06.csv.gz")
    assert "adj_factor" not in df.columns, "這份 fixture 被還原過了"
    assert float(df["close"].iloc[-1]) == pytest.approx(878.0), (
        "6830 在 2026-05-06 的未還原收盤價應該是 878.0")


def test_checkpoints_stay_in_sync_with_the_online_validator():
    """這裡的檢查點要跟 backtest/validate_indicators.py 的那組一致。

    兩邊各列一份數字遲早會分岔（改了線上那支的檢查點，CI 還在守舊的值）。
    不要求兩邊完全一樣——線上那支可以多幾個新檢查點——只要求這裡的每一組
    都還在那邊，也就是「CI 守的是一個仍然有效的檢查點」。
    """
    from backtest.validate_indicators import CHECKPOINTS as online, COL_MAP

    online_lookup = {
        (code, check_date): {COL_MAP[k]: v for k, v in values.items()}
        for code, _market, check_date, values in online
    }
    for _filename, code, check_date, expected in CHECKPOINTS:
        key = (code, check_date)
        assert key in online_lookup, (
            f"{key} 已經不在 validate_indicators.CHECKPOINTS 裡了，兩邊分岔了")
        for column, value in expected.items():
            assert online_lookup[key].get(column) == value, (
                f"{key} 的 {column}：離線測試用 {value}，"
                f"線上版用 {online_lookup[key].get(column)}")

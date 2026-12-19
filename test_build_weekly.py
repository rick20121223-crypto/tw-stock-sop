"""stock_core.build_weekly()：日線 -> 週線，以及「未收完週K」的捨棄規則。

為什麼需要這支：這段邏輯原本在全repo有五份一模一樣的複製，外加八個檔案
轉手 import 其中一份私有函式（見 build_weekly() 的 docstring）。收斂成一
份之後，它就成了長期判讀的單點相依——週線判讀吃的那根K棒是哪一根，整個
由它決定。

重點鎖兩件事：
  1. 「還沒收完的那一週不算數」——這是長期SOP判讀正確性的前提，不是效能
     或整潔問題。日線最後一筆落在週一~週四時，resample 出來的最後一根週K
     只有1~4天的資料，拿它當「最新一週」會把還沒走完的一週當成完整一週。
  2. 成交量全 NaN（INDEX）時不能變成 0——resample 的 sum 會把 NaN 加成 0，
     calc_obv() 會以為「有量而且量是0」，產生假的量能訊號。

這支刻意只用合成資料、不打任何 API。
"""
import pandas as pd
import pytest

from stock_core import build_weekly


def _daily(end: str, periods: int = 10, volume=None):
    """以 end 為最後一個交易日往回產生 periods 個工作日的日線。"""
    idx = pd.bdate_range(end=end, periods=periods)
    base = pd.Series(range(periods), dtype=float) + 100
    return pd.DataFrame({
        "date": [d.strftime("%Y-%m-%d") for d in idx],
        "open": base, "max": base + 1, "min": base - 1, "close": base,
        "volume": [1000.0] * periods if volume is None else volume,
    })


# 2026-12-14(一) ~ 2026-12-18(五) 是完整的一週，用它當最後一週來驗證
# 「收完了沒」的判斷。
@pytest.mark.parametrize("end,weekday_label,keeps_last", [
    ("2026-12-14", "週一", False),
    ("2026-12-15", "週二", False),
    ("2026-12-16", "週三", False),
    ("2026-12-17", "週四", False),
    ("2026-12-18", "週五", True),
])
def test_incomplete_final_week_is_dropped(end, weekday_label, keeps_last):
    """日線最後一筆是週五才保留最後一根週K，週一~週四一律捨棄。"""
    df_week = build_weekly(_daily(end, periods=20))
    last_week_end = pd.Timestamp(df_week["date"].iloc[-1])
    # resample("W") 的標籤是該週的週日
    this_week_sunday = pd.Timestamp("2026-12-20")

    if keeps_last:
        assert last_week_end == this_week_sunday, (
            f"{weekday_label}收盤＝這週已收完，最後一根週K應該保留，實際最後一根是 {last_week_end.date()}")
    else:
        assert last_week_end < this_week_sunday, (
            f"{weekday_label}＝這週還沒收完，最後一根週K應該被捨棄，"
            f"實際卻留著 {last_week_end.date()}")


def test_ohlc_aggregates_within_the_week():
    """週K的開高低收要是整週的開/最高/最低/收，不是任何一天的。"""
    df_day = _daily("2026-12-18", periods=5)   # 剛好一整週（週一~週五）
    df_week = build_weekly(df_day)

    assert len(df_week) == 1
    row = df_week.iloc[0]
    assert row["open"] == df_day["open"].iloc[0]
    assert row["close"] == df_day["close"].iloc[-1]
    assert row["max"] == df_day["max"].max()
    assert row["min"] == df_day["min"].min()
    assert row["volume"] == df_day["volume"].sum()


def test_all_nan_volume_stays_nan_not_zero():
    """INDEX 的 volume 全是 NaN，resample 的 sum 會加成 0——那會讓
    calc_obv() 以為「有量而且量是0」，產生假訊號，必須留成 NaN。"""
    df_day = _daily("2026-12-18", periods=10, volume=[pd.NA] * 10)
    df_week = build_weekly(df_day)

    assert not df_week.empty
    assert df_week["volume"].isna().all(), (
        f"成交量應該全部維持 NaN，實際 {df_week['volume'].tolist()}")


def test_real_volume_is_not_touched():
    df_week = build_weekly(_daily("2026-12-18", periods=10))
    assert df_week["volume"].notna().all()
    assert (df_week["volume"] > 0).all()


def test_empty_daily_returns_empty():
    """呼叫端（historical_backtest._evaluate_as_of）靠「回傳是空的」來略過
    資料不足的 as_of 日期，不能在這裡就炸掉。"""
    empty = pd.DataFrame(columns=["date", "open", "max", "min", "close", "volume"])
    assert build_weekly(empty).empty


def test_single_day_on_friday_produces_one_week():
    df_week = build_weekly(_daily("2026-12-18", periods=1))
    assert len(df_week) == 1


def test_single_day_midweek_produces_nothing():
    """只有一筆、而且那一週還沒收完 -> 沒有任何「已收完」的週K可用。"""
    assert build_weekly(_daily("2026-12-16", periods=1)).empty


def test_does_not_mutate_input():
    """呼叫端會拿同一份 df_day 接著跑日線判讀（full_check 就是這樣），
    這裡把 date 轉成 Timestamp 是在複本上做的，不能回頭改到輸入。"""
    df_day = _daily("2026-12-18", periods=10)
    before = df_day.copy()
    build_weekly(df_day)
    pd.testing.assert_frame_equal(df_day, before)


def test_production_callers_route_through_build_weekly():
    """迴歸測試：長期判讀與歷史回放都必須走這一份實作。

    原本五份複製就是這樣長出來的——有人需要一個「能餵已截好日線」的版本，
    就地再抄一份，兩邊從此各自演化。這個測試讓「又抄一份」會直接變紅。
    """
    import historical_backtest
    import multi_timeframe_check

    assert multi_timeframe_check.build_weekly is build_weekly
    assert historical_backtest.build_weekly is build_weekly

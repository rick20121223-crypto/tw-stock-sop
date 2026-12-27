"""資料不足時 _step6_left_side_platform() 回傳 (bias, None)，所有呼叫端都要擋得住。

2026-12-27 迴歸測試。我在加「平台優先」規則時新增了一個 _held_platform_support()
呼叫端，但**沒擋 None**：

    sop_decision.py:2746  _held_platform_support(df, latest, platform_support_levels)
    sop_decision.py:1608  [(s, src) for s, src in support_levels if s <= close]
    TypeError: 'NoneType' object is not iterable

這不是回測專屬的問題——那行在 evaluate_timeframe() 裡，**線上 Dashboard 與
每週通知信走的是同一條路**，任何資料長度不足以算出平台的標的都會讓整個判讀
crash。當天的 60分 封存檔測試沒踩到，因為那 61 檔資料都夠長；跑 liquidity
股票池（100 檔、含上市較晚的）第一天就炸了。

修法：擋在 _held_platform_support() 自己裡面，不是只補我那一個呼叫端——
既有呼叫端是靠外層 if 擋住的，下一個新增呼叫端的人會再踩一次同一個坑。

用法：python3 -m pytest test_platform_support_none_guard.py -q
"""
import numpy as np
import pandas as pd
import pytest

import sop_decision as sd
from stock_core import run_all_indicators


def _latest(close=100.0):
    return pd.Series({"close": close})


def test_none_support_levels_returns_none_not_typeerror():
    """最小重現：直接餵 None。"""
    assert sd._held_platform_support(pd.DataFrame({"close": [100.0]}), _latest(), None) is None


def test_empty_support_levels_still_returns_none():
    assert sd._held_platform_support(pd.DataFrame({"close": [100.0]}), _latest(), []) is None


@pytest.mark.parametrize("bars", [5, 30, 80])
def test_short_series_does_not_crash_evaluate_timeframe(bars):
    """資料不足的標的（剛上市、停牌很久）跑完整判讀不可以炸。
    這是線上每天都會遇到的情況，不是回測才有的邊界。"""
    close = np.linspace(100.0, 110.0, bars)
    df = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=bars, freq="D").astype(str),
        "open": close * 0.99, "max": close * 1.01, "min": close * 0.98,
        "close": close, "volume": np.full(bars, 1000.0),
    })
    df = run_all_indicators(df, "日")

    verdict = sd.evaluate_timeframe(df, "日")   # 不可以丟例外

    assert verdict.conclusion in ("買進", "加碼", "觀望", "賣出減碼")

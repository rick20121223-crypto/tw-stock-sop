"""
intraday（60分/5分）的抓取區間必須釘在「日K最後一根的交易日」，不能跟著
執行當下的時間跑。

2026-12-02 診斷「信的買入/減碼結論跟問 chat 得到的不一致」的結果：長期
分類原本是 (日K, 執行當下的60分/5分) 的函數，所以同一根日K在盤中不同
時刻跑會得到相反結論。實證：
  - signal_log.csv 2026-10-22 中鋼2002 同為收盤19.55，記到「觀望」與
    「買進」各一筆（同日同價反向衝突共587次）
  - notify.yml 的 168 次 schedule run，延遲中位數2.7小時，68% 落在台灣
    盤中(09:00-13:30)，一次都沒準時——排程時機無法依賴，只能讓結論與
    執行時刻無關
把 to 釘在資料日期之後，同一個已收完的盤不管幾點跑都是同一個結論。

短線頁面(pages/1_短線進場.py)要的正是即時盤中資料，所以 to_date 預設
None＝沿用舊行為(今天)，只有 full_check 會釘住。
"""
import sys
import types
from datetime import date, timedelta

import pandas as pd
import pytest


class _FakeRest:
    """記錄 historical.candles 收到的參數，回傳空資料。"""
    captured = []

    def __init__(self, api_key=None):
        self.stock = types.SimpleNamespace(
            historical=types.SimpleNamespace(candles=self._candles)
        )

    def _candles(self, **kwargs):
        _FakeRest.captured.append(kwargs)
        return {"data": []}


@pytest.fixture
def fake_fugle(monkeypatch):
    _FakeRest.captured = []
    mod = types.ModuleType("fugle_marketdata")
    mod.RestClient = _FakeRest
    monkeypatch.setitem(sys.modules, "fugle_marketdata", mod)
    return _FakeRest


def test_to_date_pins_fetch_window(fake_fugle):
    import stock_core

    stock_core.get_intraday_data("2330", "60", "key", to_date="2026-11-27")

    kw = fake_fugle.captured[-1]
    assert kw["to"] == "2026-11-27", f"to 應釘在資料日期，實際 {kw}"
    expected_from = date(2026, 11, 27) - timedelta(
        days=stock_core._INTRADAY_LOOKBACK_DAYS["60"])
    assert kw["from"] == str(expected_from), f"from 應相對資料日期回推，實際 {kw}"


def test_default_uses_taiwan_today(fake_fugle, monkeypatch):
    """
    沒帶 to_date 時沿用舊行為（抓到今天），但「今天」要取台灣時區。

    刻意注入一個「絕不可能是今天」的日期，而不是直接拿 taiwan_today() 來比：
    兩邊都呼叫同一個函式會變成同義反覆；注入值若剛好等於今天，改回
    date.today() 也照樣綠（實際踩過這個坑）。用 2020-01-01 才能真的鎖住
    「日期必須經由 taiwan_today() 取得」。
    """
    import stock_core

    monkeypatch.setattr(stock_core, "taiwan_today", lambda: date(2020, 1, 1))
    stock_core.get_intraday_data("2330", "5", "key")

    assert fake_fugle.captured[-1]["to"] == "2020-01-01"


def _synthetic_daily(n=400, end="2026-11-27"):
    idx = pd.bdate_range(end=end, periods=n)
    base = pd.Series(range(n), dtype=float) * 0.1 + 100
    return pd.DataFrame({
        "date": [d.strftime("%Y-%m-%d") for d in idx],
        "open": base, "max": base + 1, "min": base - 1,
        "close": base, "volume": [1000.0] * n,
    })


def test_full_check_pins_intraday_to_daily_bar_date(monkeypatch, fake_fugle):
    """full_check 必須把 intraday 的 to 釘在日K最後一根的交易日。"""
    import multi_timeframe_check as mtc

    monkeypatch.setattr(mtc, "get_stock_data",
                        lambda *a, **k: _synthetic_daily(end="2026-11-27"))
    seen = []
    real = mtc.get_intraday_data
    monkeypatch.setattr(mtc, "get_intraday_data",
                        lambda *a, **k: seen.append(k.get("to_date")) or pd.DataFrame())

    result = mtc.full_check("2330", "TW", "token", "fugle-key")

    assert result["資料日期"].startswith("2026-11-27")
    assert seen, "應該有嘗試抓 intraday"
    assert set(seen) == {"2026-11-27"}, f"intraday 的 to_date 應全部釘在資料日期，實際 {seen}"

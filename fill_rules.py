"""
成交規則：決定一張委託(order)實際在哪一天、用什麼價格成交，以及遇到
漲跌停鎖住時要怎麼處理。這是刻意設計成可替換的策略——`resolve_fill()`
是目前使用中的策略入口，之後要換別的規則只要改它呼叫的函式即可，不用
改呼叫端程式碼。

成交時機與價格（2026-11更新，見paper_trading.yaml的fill_price.mode）：
主帳本預設策略改為`after_hours_fixed_price()`，模擬台股真實存在的「盤後
定價交易」——訊號當天13:30收盤、收盤價已確定後，14:00-14:30這個時間窗
用那個已知的收盤價下單，所以不是前視偏誤（跟用「訊號產生當下還沒收盤
的價格」不同，收盤價在下單那一刻已經是過去發生的事實）。舊策略
`default_defer_to_next_day()`（訊號次日開盤價成交）完整保留在這個檔案
裡，沒有被取代掉程式碼本身，只是不再是`resolve_fill()`的預設——之後
想換回來，或某個帳戶想用不同策略，直接改`resolve_fill()`裡呼叫的函式
即可。回測、每日紙上交易、交易日誌手動輸入都共用`resolve_fill()`這一條
規則，不能各自寫一套。

買賣不對稱：買單遇漲停鎖住，最多順延`max_buy_defer_days`個交易日（含
signal_date當天起算的第1次嘗試），超過就直接取消（status="cancelled"）
——避免追高鎖死股無限期占用資金額度。賣單遇跌停鎖住則不設上限，順延到
真的賣出為止（status="deferred"）——因為部位已經持有，沒有「取消賣出」
這種選項，只能等解鎖。

限制：鎖住判斷只用每日收盤價（EOD OHLC）跟前一天收盤價比較，沒有逐筆/
五檔資料，無法判斷盤中實際有沒有機會成交——只要收盤價剛好等於前一天
收盤價±10%（四捨五入到小數點後2位）的價位，就假設當天完全沒有成交機會
（買單遇漲停鎖住／賣單遇跌停鎖住），這是刻意的簡化，也沒有模擬台股實際
依價格區間變動的最小跳動單位（tick size）表。這個簡化也隱含假設「鎖住
當天的開盤價」沒有意義可用（即使實際上鎖住前可能有一小段時間還沒鎖），
跟判斷鎖住的收盤價基準保持一致。

處置股／暫停交易／下市（複查後新規則）：處置股允許買進（見
eligibility.py），但持有中若轉為處置、暫停交易、下市，賣單會賣不掉，
行為比照跌停鎖住——不設嘗試次數上限、一路順延到真的能賣為止
（status="deferred"）。判斷依據不是價格（這幾種狀態不是用收盤價算出
來的），而是呼叫端自己查好的`is_halted(code, date) -> bool`（例如查
TWSE處置公告），只有賣單會用到。跌停鎖住跟處置/暫停交易/下市共用同一套
「順延」機制（status沿用deferred/cancelled，不新增狀態值），但原因會
分別記在`FillOutcome.defer_reason`，方便事後稽核分辨是哪一種鎖住。
"""

from dataclasses import dataclass
from datetime import date
from typing import Callable, Dict, List, Optional

# price_lookup(code, date) -> {"open": float, "close": float, "prev_close": float}
# 或 None（查無資料）
PriceLookup = Callable[[str, date], Optional[Dict[str, float]]]

# is_halted(code, date) -> True代表當天因處置/暫停交易/下市等公告原因賣不掉
# （不分價格，由呼叫端自己查好官方公告資料傳入）
HaltLookup = Callable[[str, date], bool]


@dataclass
class FillOutcome:
    filled: bool
    fill_date: Optional[date] = None
    fill_price: Optional[float] = None
    status: str = "pending"  # "filled" / "deferred" / "cancelled"
    defer_reason: Optional[str] = None  # "漲停"/"跌停"/"處置或暫停交易或下市"；filled=True時維持None


def _is_locked(side: str, close: float, prev_close: float, limit_pct: float) -> bool:
    if prev_close <= 0:
        return False
    limit_up = round(prev_close * (1 + limit_pct), 2)
    limit_down = round(prev_close * (1 - limit_pct), 2)
    if side == "買":
        return round(close, 2) == limit_up
    elif side == "賣":
        return round(close, 2) == limit_down
    raise ValueError(f"未知的買賣方向: {side!r}")


def default_defer_to_next_day(code: str, side: str, signal_date: date,
                               trading_dates: List[date], price_lookup: PriceLookup,
                               limit_pct: float = 0.10,
                               max_buy_defer_days: int = 3,
                               max_sell_defer_days: Optional[int] = None,
                               is_halted: Optional[HaltLookup] = None) -> FillOutcome:
    """預設策略：在signal_date之後的第一個交易日用那天的開盤價成交；若
    那天「鎖住」（買單遇漲停／賣單遇跌停，用收盤價判斷），順延到下一個
    可成交日，一樣用那天的開盤價成交，依此類推。signal_date當天本身永遠
    不是候選成交日——訊號是用signal_date的收盤資料判斷出來的，同一天不
    可能先看到收盤資料又回頭用同一天的價格成交。

    買單最多嘗試`max_buy_defer_days + 1`次（從signal_date之後第一個交易日
    起算 + 之後最多`max_buy_defer_days`個交易日），超過還是鎖住就回傳
    status="cancelled"。賣單在`max_sell_defer_days`為None時不設嘗試次數
    上限，把`trading_dates`用完還賣不掉才回傳status="deferred"（不是
    "cancelled"——部位還在，之後有新的交易日清單進來可以再試）；若指定了
    `max_sell_defer_days`，行為跟買單一樣用「嘗試次數上限」處理，但賣單
    用完次數後回傳的是"deferred"不是"cancelled"（沒有「取消賣出」這個
    概念）。

    trading_dates：候選交易日清單，必須依時間升冪排列，且包含signal_date
    之後的交易日（由呼叫端提供，這個函式不自己算交易日曆；signal_date
    當天或之前的日期會被忽略，不當作候選）。

    查無價格資料（price_lookup回傳None）時視為「還不知道能不能成交」，
    回傳status="deferred"但fill_date/fill_price都是None，不會往後硬跳過
    去猜——之後有資料了再重新呼叫一次即可。

    is_halted：只有side="賣"才會檢查（買單不會遇到「持有中」這個問題，
    合格性檢查在eligibility.py那層就先擋掉了）。回傳True的那天不查價格、
    直接當作賣不掉處理，跟跌停鎖住共用順延機制，但defer_reason分開記。"""
    if side == "買":
        max_attempts = max_buy_defer_days + 1
    else:
        max_attempts = (max_sell_defer_days + 1) if max_sell_defer_days is not None else None

    candidates = [d for d in trading_dates if d > signal_date]
    last_defer_reason: Optional[str] = None
    for attempt, d in enumerate(candidates):
        if max_attempts is not None and attempt >= max_attempts:
            break
        if side == "賣" and is_halted is not None and is_halted(code, d):
            last_defer_reason = "處置或暫停交易或下市"
            continue
        price = price_lookup(code, d)
        if price is None:
            return FillOutcome(filled=False, status="deferred", defer_reason=last_defer_reason)
        if _is_locked(side, price["close"], price["prev_close"], limit_pct):
            last_defer_reason = "漲停" if side == "買" else "跌停"
            continue
        return FillOutcome(filled=True, fill_date=d, fill_price=price["open"], status="filled")

    if side == "買" and max_attempts is not None and len(candidates) >= max_attempts:
        return FillOutcome(filled=False, status="cancelled", defer_reason=last_defer_reason)
    return FillOutcome(filled=False, status="deferred", defer_reason=last_defer_reason)


def after_hours_fixed_price(code: str, side: str, signal_date: date, trading_dates: List[date],
                             price_lookup: PriceLookup, limit_pct: float = 0.10,
                             max_buy_defer_days: int = 3,
                             max_sell_defer_days: Optional[int] = None,
                             is_halted: Optional[HaltLookup] = None) -> FillOutcome:
    """盤後定價交易策略：用signal_date當天（已收盤、價格已確定）起算的
    收盤價下單，鎖住時往後順延，一樣用當天收盤價。跟`default_defer_to_
    next_day()`幾乎同一套順延/取消/is_halted邏輯，差異只有兩點：①候選
    交易日從signal_date當天就開始算（不是之後第一天），②成交價用
    `price["close"]`不是`price["open"]`。

    `max_buy_defer_days`的語意因此也跟著微調：第1次嘗試就是signal_date
    當天，超過signal_date當天起算的`max_buy_defer_days+1`次嘗試都鎖住
    才取消（原策略是「signal_date之後」的第1天起算）。"""
    if side == "買":
        max_attempts = max_buy_defer_days + 1
    else:
        max_attempts = (max_sell_defer_days + 1) if max_sell_defer_days is not None else None

    candidates = [d for d in trading_dates if d >= signal_date]
    last_defer_reason: Optional[str] = None
    for attempt, d in enumerate(candidates):
        if max_attempts is not None and attempt >= max_attempts:
            break
        if side == "賣" and is_halted is not None and is_halted(code, d):
            last_defer_reason = "處置或暫停交易或下市"
            continue
        price = price_lookup(code, d)
        if price is None:
            return FillOutcome(filled=False, status="deferred", defer_reason=last_defer_reason)
        if _is_locked(side, price["close"], price["prev_close"], limit_pct):
            last_defer_reason = "漲停" if side == "買" else "跌停"
            continue
        return FillOutcome(filled=True, fill_date=d, fill_price=price["close"], status="filled")

    if side == "買" and max_attempts is not None and len(candidates) >= max_attempts:
        return FillOutcome(filled=False, status="cancelled", defer_reason=last_defer_reason)
    return FillOutcome(filled=False, status="deferred", defer_reason=last_defer_reason)


def resolve_fill(code: str, side: str, signal_date: date, trading_dates: List[date],
                  price_lookup: PriceLookup, limit_pct: float = 0.10,
                  max_buy_defer_days: int = 3,
                  max_sell_defer_days: Optional[int] = None,
                  is_halted: Optional[HaltLookup] = None) -> FillOutcome:
    """目前使用中的成交規則入口，預設行為=after_hours_fixed_price（盤後
    定價交易，訊號當天收盤價）。要換別的策略時（例如改回次日開盤價），
    呼叫端改引用別的函式即可，不用改這個函式的呼叫方式。"""
    return after_hours_fixed_price(code, side, signal_date, trading_dates, price_lookup,
                                    limit_pct, max_buy_defer_days, max_sell_defer_days, is_halted)

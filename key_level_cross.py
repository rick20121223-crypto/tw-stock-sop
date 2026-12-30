"""
「📍 關鍵價位穿越」的偵測邏輯，只給 notify_email.py 的每日通知信用。

這是**純提示層**：不參與任何計分、不改 classify_final()／「最終建議」，也
不寫進 signal_log.csv／signal_changes.csv。目的只有一個——每天用一行告訴
使用者「這檔今天穿過了哪個事先就存在的關鍵價位」，剩下的買賣結論一律以
SOP 既有的四類分類為準。

偵測一律只用**日K**，而且只比較「最後一根」跟「前一根已收完的K棒」：
    站上：前收 < 前一日均線，且今收 >= 今日均線
    跌破：前收 >= 前一日均線，且今收 < 今日均線
這個寫法天然解決「連兩天都在線上」不該重複通知的問題（第二天前收已經在
線上，條件就不成立），也讓「今收剛好等於均線」落在「站上」那一側。

左側平台重用 sop_decision._find_platform_support_resistance()，不另外寫
一套——既有的平台定義（pivot 窗口、叢集容忍帶、至少觸碰幾次、回看長度）
跟 Step6 計分用的是同一份，提示跟判讀講的才會是同一個平台。唯一的差別是
餵進去的資料截到**前一根K棒（含）為止**，候選價位才不會被今天這根K棒自己
改掉（不然就變成「今天穿越了今天才長出來的價位」）。

排序與「每檔最多一行」的取捨（使用者 2026-12-30 指定）：
    類別：跌破 → 壓力過不去 → 站上
    同類中：35MA（生死線）與左側平台優先
    再同級：離今天收盤最遠的那個價位
同一檔同方向穿越好幾個價位時，上面這把尺同時決定「只留哪一個」與整個區塊
的列出順序——同類只會留下一個，所以「35MA與平台優先」實際上是在跨股票排序
時發揮作用。

資料不足（新上市、暖身不夠長）時的原則：**略過該條均線、略過平台那一項，
不要讓整檔失敗**。每一條都各自檢查自己要的欄位與 NaN。
"""

from typing import Dict, List, Optional, Tuple

import pandas as pd

from sop_decision import RULES, _find_platform_support_resistance
from stock_core import HALF_YEAR_MA, KEY_MA, ma_slope

# 要盯的日線均線。刻意只挑這五條、不直接拿 TIMEFRAME_MA_PERIODS["日"] 整組
# （那組還有 5/10MA）：短均線幾乎天天被穿越，列進每日通知只會變成噪音。
WATCHED_MA_PERIODS = (20, 35, 60, 120, 240)

PLATFORM_NAME = "左側平台"

# 事件類別的排列順序（數字小的排前面、也優先被選為那一檔唯一的一行）
KIND_ORDER = {"跌破": 0, "壓力過不去": 1, "站上": 2}


def _ma_label(period: int) -> str:
    return f"日線{period}MA"


def _is_priority_level(level_name: str) -> bool:
    """同類事件裡優先列出的價位：35MA（生死線）與左側平台。"""
    return level_name in (PLATFORM_NAME, _ma_label(_key_ma_period()))


def _key_ma_period() -> int:
    """日線生死線的期數，從 KEY_MA 推回來（不要在這裡另外寫死 35）。"""
    return int(KEY_MA["日"].removeprefix("MA"))


def _half_year_ma_period() -> int:
    return int(HALF_YEAR_MA["日"].removeprefix("MA"))


def _ma_note(df: pd.DataFrame, period: int) -> str:
    """均線事件括號裡的字：生死線標記 + 均線方向。方向算不出來就不寫。"""
    bits = []
    if period == _key_ma_period():
        bits.append("生死線")
    slope = ma_slope(df, f"MA{period}")
    if slope in ("上揚", "走平", "下彎"):
        bits.append(slope)
    return "，".join(bits)


def _ma_values(df: pd.DataFrame) -> Dict[int, float]:
    """今天這根K棒上各條關鍵均線的值；算不出來（欄位不存在／暖身不足）的
    不放進來，呼叫端因此不用再各自判斷資料夠不夠。"""
    cur = df.iloc[-1]
    values = {}
    for period in WATCHED_MA_PERIODS:
        col = f"MA{period}"
        if col not in df.columns:
            continue
        value = cur[col]
        if pd.isna(value) or value <= 0:
            continue
        values[period] = float(value)
    return values


def _ma_events(df: pd.DataFrame) -> List[dict]:
    prev, cur = df.iloc[-2], df.iloc[-1]
    prev_close, close = float(prev["close"]), float(cur["close"])
    events = []
    for period in WATCHED_MA_PERIODS:
        col = f"MA{period}"
        if col not in df.columns:
            continue
        prev_ma, ma = prev[col], cur[col]
        if pd.isna(prev_ma) or pd.isna(ma):
            continue  # 這條均線暖身不足，略過它就好，其他條照算
        if prev_close < prev_ma and close >= ma:
            kind = "站上"
        elif prev_close >= prev_ma and close < ma:
            kind = "跌破"
        else:
            continue
        events.append({"kind": kind, "level": float(ma),
                        "level_name": _ma_label(period),
                        "note": _ma_note(df, period)})
    return events


def _platform_levels(df: pd.DataFrame) -> List[float]:
    """左側平台候選價位（支撐與壓力合併成一份價位清單）。

    餵給 _find_platform_support_resistance() 的是 df.iloc[:-1]，也就是到前一
    根K棒（含）為止的資料——今天這根K棒不可以參與算價位（見模組說明）。
    支撐與壓力在這裡不分家：同一個價位從下往上收上去就是突破、從上往下收
    破就是跌破，提示要講的是「穿越」本身。
    """
    if len(df) < 3:
        return []
    levels = _find_platform_support_resistance(df.iloc[:-1], "日", df.iloc[-2])
    if levels is None:
        return []  # 左側K棒不足，平台這一項略過，均線那幾條照常
    support, resistance = levels
    return [float(price) for price, _src in list(support) + list(resistance)
            if price and not pd.isna(price) and price > 0]


def _platform_events(df: pd.DataFrame, platform_levels: List[float]) -> List[dict]:
    prev_close = float(df.iloc[-2]["close"])
    close = float(df.iloc[-1]["close"])
    events = []
    for level in platform_levels:
        if prev_close < level and close >= level:
            kind = "站上"
        elif prev_close >= level and close < level:
            kind = "跌破"
        else:
            continue
        events.append({"kind": kind, "level": level,
                        "level_name": PLATFORM_NAME, "note": ""})
    return events


def _resistance_fail_event(df: pd.DataFrame, platform_levels: List[float],
                            ma_values: Dict[int, float]) -> Optional[dict]:
    """「壓力過不去」：今天摸到了收盤上方最近的那道壓力，卻收不上去。

    壓力來源只取左側平台、35MA、120MA（使用者指定的三種），門檻百分比放在
    sop_rules.yaml 的 key_level_cross 區塊（暫定值，非老師給的數字）。
    """
    cur = df.iloc[-1]
    if "max" not in df.columns or pd.isna(cur["max"]):
        return None  # 沒有最高價就無從判斷「有沒有摸到」，略過這一項
    close, high = float(cur["close"]), float(cur["max"])

    candidates: List[Tuple[float, str]] = [(p, PLATFORM_NAME) for p in platform_levels]
    for period in (_key_ma_period(), _half_year_ma_period()):
        if period in ma_values:
            candidates.append((ma_values[period], _ma_label(period)))

    above = [(price, name) for price, name in candidates if price > close]
    if not above:
        return None
    level, level_name = min(above, key=lambda item: item[0])

    cfg = RULES["key_level_cross"]
    if high >= level * cfg["resistance_touch_pct"] \
            and close < level * cfg["resistance_fail_pct"]:
        return {"kind": "壓力過不去", "level": level, "level_name": level_name,
                "note": "", "high": high}
    return None


def _next_level(pool: List[float], ref: float, upward: bool) -> Optional[float]:
    """同方向最近的下一個價位；沒有就回 None（呼叫端省略「下一關」）。"""
    candidates = [p for p in pool if (p > ref if upward else p < ref)]
    if not candidates:
        return None
    return min(candidates) if upward else max(candidates)


def _sort_key(event: dict, close: float) -> tuple:
    return (KIND_ORDER.get(event["kind"], 9),
            0 if _is_priority_level(event["level_name"]) else 1,
            -abs(event["level"] - close))


def detect(df: Optional[pd.DataFrame]) -> Optional[dict]:
    """回傳這檔股票今天最值得提的**一個**關鍵價位事件，沒有就回 None。

    df：notify_email._check_long() 手上那份日K（已經算完均線），不會另外打
    任何 API。欄位不足、根數不足、算不出任何事件時一律回 None——提示層不該
    讓任何一檔股票的 SOP 判讀失敗。

    回傳的 dict：
        kind        "跌破" / "壓力過不去" / "站上"
        level       被穿越（或過不去）的價位
        level_name  "日線35MA" / "左側平台" …
        note        括號裡的補充字（"生死線，下彎"），沒有就空字串
        close       今收
        high        今高（只有「壓力過不去」有）
        next_level  同方向最近的下一關，沒有就 None
    """
    if df is None or not isinstance(df, pd.DataFrame) or len(df) < 2:
        return None
    if "close" not in df.columns:
        return None
    prev_close, close = df.iloc[-2]["close"], df.iloc[-1]["close"]
    if pd.isna(prev_close) or pd.isna(close) or close <= 0:
        return None
    close = float(close)

    platform_levels = _platform_levels(df)
    ma_values = _ma_values(df)

    events = _ma_events(df) + _platform_events(df, platform_levels)
    fail = _resistance_fail_event(df, platform_levels, ma_values)
    if fail is not None:
        events.append(fail)
    if not events:
        return None

    event = min(events, key=lambda e: _sort_key(e, close))

    # 「下一關」的候選池是所有已知價位（均線 + 平台），四捨五入到兩位小數
    # 去掉實質上同一個價位的重複項。
    pool = sorted({round(p, 2) for p in list(ma_values.values()) + platform_levels})
    if event["kind"] == "跌破":
        next_level = _next_level(pool, close, upward=False)
    elif event["kind"] == "站上":
        next_level = _next_level(pool, close, upward=True)
    else:  # 壓力過不去：同方向是往上，下一關在那道壓力之上
        next_level = _next_level(pool, event["level"], upward=True)

    return {**event, "close": close, "next_level": next_level}


def sort_key(row: dict) -> tuple:
    """整個區塊跨股票的排列順序，用的是跟「每檔留哪一行」同一把尺。"""
    return _sort_key(row, row["close"])

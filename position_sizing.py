"""
部位規模計算：用「進場價到停損價的距離」反推股數，同時受單檔部位上限、
現金、持股檔數上限三個限制，取最小值——呼應performance.py「沒有停損價
就不計入R倍數」的同一套設計語言：沒有有效停損價就直接拒絕，不會算出一個
沒有風險依據的股數。純函式，不依賴Streamlit，供第3個月的自動引擎直接
呼叫。

限制：`shares_by_cash`沒有預先扣掉手續費（只用`cash_available / entry_price`
粗算），實際下單金額會比這裡算出的再多一點點手續費，這是已知的簡化。

加碼：單檔部位上限管的是「加完之後的總部位」，所以呼叫端加碼時要傳
`existing_position_value`（目前已持有部位的市值）。不傳的話同一檔連續加碼
可以疊到遠超過上限——這不是假設性的問題，2026-12-19 的回測實測就踩到了
（詳見`calc_position_size`的docstring）。

整張/零股處理（見paper_trading.yaml的lot_handling.mode）：三個限制取最小值
算出的股數，不保證是1000的倍數。`lot_mode="odd_lot"`（預設）維持原始股數
不作處理，用零股成交湊到那個股數；`lot_mode="skip"`則往下捨去到最近的
1000倍數，捨去後若變成0代表連一張都買不起，整筆核准失敗（不開零股倉位）。
這個模組本身是純函式，不讀yaml設定——`lot_mode`的預設值由呼叫端（紙上
交易引擎）從paper_trading.yaml讀出來傳入，這裡只負責套用該選項的計算
邏輯。
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

_LOT_SIZE = 1000

_CONSTRAINT_LABELS = {
    "risk": "單筆最大虧損",
    "position_cap": "單檔部位上限",
    "cash": "現金",
}


@dataclass
class PositionSizeResult:
    shares: int
    approved: bool
    binding_constraint: Optional[str]  # "risk" / "position_cap" / "cash" / "holdings_count" / "invalid_stop_loss" / "stop_too_close" / "lot_size" / None
    reasons: List[str]


def calc_position_size(equity: float, entry_price: float, stop_loss: Optional[float],
                        cash_available: float, current_holdings_count: int,
                        account, lot_mode: str = "odd_lot",
                        existing_position_value: float = 0.0,
                        min_stop_distance_pct: float = 0.0) -> PositionSizeResult:
    """account需要有`max_loss_pct`/`max_position_pct`/`max_holdings_count`
    三個屬性（即`ledger_store.Account`）。

    existing_position_value：這檔**目前已持有部位的市值**，加碼時要傳。
    單檔部位上限管的是「加完之後的總部位」，不是「這一筆」——不扣掉已持有
    的部分，同一檔連續加碼好幾次就可以疊到遠超過上限。
    （2026-12-19 實測：回測裡 2303 被加碼19次、累計買進230萬，帳戶只有
    100萬。原本這個函式的 docstring 只說「加碼情境的持股檔數上限判斷不
    適用，由呼叫端自行處理」，呼叫端照辦了檔數那半、卻漏掉部位上限這半
    ——所以改成讓這個函式自己認得加碼，不要把半套規則留給呼叫端。）
    預設 0.0＝開新倉，行為跟加這個參數之前完全相同。
    已持有市值已經吃滿上限時，回傳shares=0、binding_constraint=
    "position_cap"（不是錯誤，就是「這檔不能再加了」）。

    持股檔數上限只對「開新倉」有意義（加碼不會多占一個空位），加碼情境
    請由呼叫端傳`current_holdings_count=0`跳過那項檢查。

    lot_mode："odd_lot"（預設）=維持原始股數、用零股成交；"skip"=捨去到
    最近的1000倍數，捨去後為0就整筆核准失敗（見模組docstring）。

    min_stop_distance_pct：最小停損距離（占進場價的比例）。停損價離進場價
    不到這個比例就回傳`binding_constraint="stop_too_close"`、拒絕下單——
    「低於進場價」擋不掉「差1e-13」那種格子，而那種格子算出來的股數跟R倍數
    都沒有風險依據（2026-12-25 回測實測單筆R = -3.4e14）。預設0.0＝不檢查，
    行為跟加這個參數之前完全相同；真正的值由呼叫端從trading_rules.yaml的
    `risk_guard.min_stop_distance_pct`讀出來傳入（跟lot_mode同一個做法，
    這個模組是純函式、不讀yaml）。"""
    if current_holdings_count >= account.max_holdings_count:
        return PositionSizeResult(
            shares=0, approved=False, binding_constraint="holdings_count",
            reasons=[f"已達持股檔數上限（{account.max_holdings_count}檔）"],
        )

    if stop_loss is None or stop_loss >= entry_price:
        return PositionSizeResult(
            shares=0, approved=False, binding_constraint="invalid_stop_loss",
            reasons=["沒有有效停損價（必須低於進場價），無法用風險反推股數"],
        )

    risk_per_share = entry_price - stop_loss
    # 「低於進場價」還不夠：差一點點的停損價算出來的股數沒有風險依據
    # （分母趨近0，股數與R倍數都會炸開）。剛好等於門檻算有效。
    if min_stop_distance_pct and risk_per_share < entry_price * min_stop_distance_pct:
        return PositionSizeResult(
            shares=0, approved=False, binding_constraint="stop_too_close",
            reasons=[f"停損價距進場價僅 {risk_per_share / entry_price:.3%}，"
                     f"低於最小停損距離 {min_stop_distance_pct:.1%}，視同無效停損"],
        )
    # 單檔部位上限扣掉已持有市值＝這筆還能加多少（開新倉時
    # existing_position_value=0，等同沒有這層扣除）。已經吃滿時是負數，
    # math.floor 後會是負的，下面 final_shares <= 0 的分支會擋掉。
    position_cap_headroom = equity * account.max_position_pct - existing_position_value
    candidates: Dict[str, int] = {
        "risk": math.floor(equity * account.max_loss_pct / risk_per_share),
        "position_cap": math.floor(position_cap_headroom / entry_price),
        "cash": math.floor(cash_available / entry_price),
    }
    binding_constraint = min(candidates, key=candidates.get)
    final_shares = candidates[binding_constraint]
    label = _CONSTRAINT_LABELS[binding_constraint]

    if final_shares <= 0:
        return PositionSizeResult(
            shares=0, approved=False, binding_constraint=binding_constraint,
            reasons=[f"依{label}限制，可買股數為0"],
        )

    if lot_mode == "skip":
        rounded_shares = (final_shares // _LOT_SIZE) * _LOT_SIZE
        if rounded_shares <= 0:
            return PositionSizeResult(
                shares=0, approved=False, binding_constraint="lot_size",
                reasons=[f"依{label}限制可買{final_shares}股，不足一張（{_LOT_SIZE}股）且"
                         f"lot_mode=skip，不開零股倉位，整筆跳過"],
            )
        final_shares = rounded_shares

    return PositionSizeResult(
        shares=final_shares, approved=True, binding_constraint=binding_constraint,
        reasons=[f"依{label}限制，核准{final_shares}股"],
    )


def prioritize_candidates(candidates: List[Dict], sort_key: str = "avg_trade_value_20d",
                           descending: bool = True) -> List[Dict]:
    """同一天訊號數超過空位/現金時的排序。candidates的每個元素至少要有
    `sort_key`指定的那個欄位；回傳一份新的list（不修改原始dict），依
    `sort_key`排序後，每個元素多加`priority_rank`（1起算）跟
    `priority_reason`兩個欄位，供呼叫端寫進`Order.priority_rank`/
    `priority_reason`留下稽核紀錄。"""
    ordered = sorted(candidates, key=lambda c: c[sort_key], reverse=descending)
    direction = "由高到低" if descending else "由低到高"
    result = []
    for i, c in enumerate(ordered, start=1):
        updated = dict(c)
        updated["priority_rank"] = i
        updated["priority_reason"] = f"依{sort_key}{direction}排序，第{i}名"
        result.append(updated)
    return result

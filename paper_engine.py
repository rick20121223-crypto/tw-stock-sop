"""紙上交易／回測共用的執行核心：訊號 → 委託 → 成交。

為什麼需要這個模組：`position_sizing` / `fill_rules` / `performance` 三個
模組在這之前全 repo 只有測試在呼叫，沒有任何生產程式用過——「訊號→委託→
成交→損益」這條線從來沒有被接起來過。回測需要它，之後的每日紙上交易也
需要同一條線。各寫一套的話，回測驗證過的規則會跟實際執行的規則分岔，而
回測的全部意義就是「驗證實際會執行的那套規則」。

分工（這個模組刻意只做「執行層」，不做判讀）：
    訊號怎麼來      sop_decision.evaluate_timeframe / combine_timeframes
    部位規模怎麼算   position_sizing.calc_position_size
    成交怎麼決定     fill_rules.resolve_fill（模式由 paper_trading.yaml 決定）
    損益怎麼算      performance.match_fifo / compute_stats
    合格性          eligibility.is_eligible
這裡是把它們串起來的那條線，外加兩件「只有串起來才需要決定」的事：停損價
怎麼查、賣出要賣多少。

兩個明確的簡化（寫在這裡而不是藏在程式碼裡，因為它們會影響回測結論）：

① 賣出減碼＝全部出場。SOP 的「減碼」字面上是部分出場，但 sop_rules.yaml
   裡**沒有任何減碼比例的規則**（entry_rules.trial/add_position 的
   implemented 都還是 false）。任何百分比都是我們自己編的數字，而 100%
   是唯一不用編的那個，所以先全出，並在回測報告的限制欄位寫明。之後老師
   的減碼比例規則補進 yaml，改這裡一個函式即可。

② 不模擬當沖。盤後定價交易（目前的成交模式）本來就不可能當天買當天賣，
   所以 `Fill.is_day_trade` 一律 False、證交稅一律不套當沖減半。

停損出場（2026-12-20 新增）：在這之前引擎**只有**「SOP 說賣出減碼」一種出場，
而 `calc_position_size()` 是**假設你會在停損價出場**才算得出股數的——那個「單筆
最大虧損 1% 淨值」的保證因此是虛構的。實測（流動性前100中性股票池、9個月）：
17% 的交易虧損超過 1R、10筆超過 2R、3筆超過 5R，最大回撤 33%。

兩個刻意的設計選擇：
  - **收盤跌破停損價 → 當天收盤價出場**，不是「盤中碰到停損價就在停損價成交」。
    成交模式是盤後定價交易（見 fill_rules），那個制度下根本下不了盤中停損單，
    是收盤後才決定、用收盤價成交。假設總是在停損價成交會低估跳空風險——實際
    上收盤可能遠低於停損價，虧損因此仍可能超過 1R，那是真實的、要留著。
  - **用進場當下記錄的停損價，不是每天重算的移動停損**。這次要修的是「部位
    大小的依據從沒被執行」這個自相矛盾，固定停損才對得起當初的計算。移動
    停損是另一個策略問題（而且 SOP 自己的結構出場——生死線下彎又跌破——本來
    就在 key_ma_down_veto 裡了），不在這次範圍。
  - 同一檔有加碼時用**最後一次**買進的停損價（最新一次的判斷）。

⚠️ 合格性只做了流動性這一項。eligibility.is_eligible() 還有處置股/全額交割股/
新股上市未滿N日三項檢查，但那些要即時查 TWSE 公告，資料來源還沒接
（eligibility.py 開頭列了待接的官方來源）。自選核心持股清單看不出差別，
換成流動性前N名的中性股票池時就會咬人——回測可能買了你當時實際上買不到
（或不該買）的股票，方向是讓回測變好看。這條要寫進報告限制。

ETF 判斷用「代號以 00 開頭」——跟 backtest/data_fetch._is_ordinary_stock_code
同一個約定（那裡也是用 00 開頭把 ETF/ETN 排除在一般個股之外），只影響
證交稅率（ETF 0.1% vs 一般股 0.3%）。
"""

from dataclasses import dataclass, field, replace
from datetime import date
from typing import Dict, List, Optional

import pandas as pd

from fill_rules import HaltLookup, PriceLookup, resolve_fill
from ledger_store import Order
from performance import (
    COSTS,
    PAPER_TRADING,
    TRADING_RULES,
    Fill,
    apply_slippage,
    calc_fee,
    calc_sell_tax,
)
from position_sizing import calc_position_size, prioritize_candidates
from sop_decision import RULES

BUY_SIGNALS = ("買進", "加碼")
SELL_SIGNALS = ("賣出減碼",)
# 停損出場的理由字串。跟 SOP 的「賣出減碼」分開記，事後才分得出一筆出場是
# 結構轉弱還是風險控制。
STOP_EXIT_REASON = "停損出場"
TRIAL_EXIT_REASON = "試單出場"

_STOP_LOSS_MA = RULES["entry_rules"]["trial"]["failure_exit"]["stop_loss_ma"]
_PRIORITY = TRADING_RULES["priority"]
# 20日均成交值門檻：低於這個數字不買（買得進去也賣不掉，滑價與衝擊成本都
# 不是這個回測模型能表達的）。單一來源是 trading_rules.yaml 的 liquidity 區塊。
_MIN_AVG_TRADE_VALUE = TRADING_RULES["liquidity"]["min_avg_trade_value_20d"]


@dataclass
class SignalRow:
    """一檔股票在某個 as_of 日期的判讀結果 ＋ 執行層需要的價格資料。

    `close` 一律是**實際價（未還原）**：訊號可以用還原價算（除權息會讓
    指標失真），但下單價格與損益必須是當時真的能成交的價格。
    """
    code: str
    name: str
    signal: str                       # classify_final 的四個桶之一
    close: float                      # 實際（未還原）收盤價
    stop_loss: Optional[float] = None
    avg_trade_value_20d: float = 0.0   # 同日訊號太多時的排序依據（預設鍵）
    # 20日報酬率（還原序列、只到 as_of），priority.sort_key="momentum_20d"
    # 時的排序依據。預設 0.0 代表「沒算」——只有回測 runner 會餵，每日
    # 紙上交易與 pages/ 的呼叫端不傳，那些情境本來就沒有在搶空位。
    momentum_20d: float = 0.0
    entry_reason_detail: str = ""
    trial_entry: bool = False          # 這天的買訊來自試單例外（Verdict.trial_entry）
    # 這天成立的試單出場條件（sop_decision.trial_exit_triggers 的鍵）。只有
    # plan_orders 的 trial_codes 點名的部位會用到。
    trial_exits: tuple = ()


# priority.sort_key -> 從 SignalRow 取哪個值。2026-12-26 之前這裡是寫死的
# `row.avg_trade_value_20d`，sort_key 寫什麼都一樣（見
# test_priority_sort_key.py 的模組 docstring）。查不到的鍵**直接炸**，不要
# 靜默退回成交值——那會讓實驗以為自己換了排序、其實跑的是對照組。
_SORT_VALUE_GETTERS = {
    "avg_trade_value_20d": lambda row: row.avg_trade_value_20d,
    "momentum_20d": lambda row: row.momentum_20d,
}


def momentum_cutoff(signals: List["SignalRow"], min_rank: float) -> float:
    """當天「前 min_rank 比例」的動能門檻值；低於它的不准買進。

    母體是**當天整個股票池**（傳進 plan_orders 的 signals 含全部標的），不是
    當天的買進候選——候選只有兩三檔時「前 30%」會變成 0~1 檔，門檻就失去意義。

    用 quantile 不用排名序號：同動能的平手要一起過或一起不過，用序號切會依
    list 順序決定誰進誰出，那是沒有依據的隨機性。
    """
    if not 0 < min_rank <= 1:
        raise ValueError(
            f"min_momentum_rank={min_rank!r} 必須在 (0, 1] 之間"
            "（0 會刷掉全部、>1 沒有意義，兩者都會跑出一張全空的表卻『成功』）")
    values = sorted(r.momentum_20d for r in signals)
    if not values:
        return float("-inf")
    # 前 min_rank 比例 → 取 (1 - min_rank) 分位數當下限
    idx = int(len(values) * (1 - min_rank))
    idx = min(idx, len(values) - 1)
    return values[idx]


@dataclass
class PlanResult:
    orders: List[Order] = field(default_factory=list)
    # 被排除的候選與原因，給回測報告/事後稽核用（例如「現金不夠」「沒有
    # 有效停損價」到底刷掉了多少筆）。不記的話只會看到「這天沒下單」。
    skipped: List[Dict] = field(default_factory=list)


def stop_loss_price(df_day: pd.DataFrame, scenario: Optional[str] = None) -> Optional[float]:
    """用日線最後一根K棒的防守均線值當停損價。

    均線欄位來自 sop_rules.yaml 的
    entry_rules.trial.failure_exit.stop_loss_ma.日（default／scenarios），
    不在程式碼裡寫死——那張表就是老師「進場週期對齊停損週期」那條鐵律的
    機器可讀版本。

    scenario：指定 scenarios 裡的某一條（MA5／MA35／MA120）跑敏感度對照。
    不指定就用 default。指定了不存在於 scenarios 的欄位會直接 raise，不會
    靜默套 default——跟 fill_rules 對未知成交模式的處理同一個態度。

    回傳 None 代表那條均線在這根K棒上還是 NaN（暖身不足）。呼叫端會因此
    拿不到有效停損價，calc_position_size() 會拒絕核准——這是正確行為，
    不是要在這裡補一個猜的數字。
    """
    cfg = _STOP_LOSS_MA["日"]
    if scenario is None:
        ma_col = cfg["default"]
    elif scenario in cfg["scenarios"]:
        ma_col = scenario
    else:
        raise ValueError(
            f"未知的停損情境 {scenario!r}，sop_rules.yaml 的 stop_loss_ma.日.scenarios "
            f"只有 {cfg['scenarios']}"
        )
    if df_day.empty or ma_col not in df_day.columns:
        return None
    value = df_day.iloc[-1][ma_col]
    return None if pd.isna(value) else float(value)


def plan_orders(as_of_date: date, account, equity: float, cash: float,
                 positions: List, signals: List[SignalRow],
                 lot_mode: Optional[str] = None,
                 universe_version: str = "",
                 position_stops: Optional[Dict[str, float]] = None,
                 pending_codes: Optional[set] = None,
                 min_stop_distance_pct: Optional[float] = None,
                 priority: Optional[Dict] = None,
                 min_momentum_rank: Optional[float] = None,
                 trial_codes: Optional[set] = None,
                 trial_pct: Optional[float] = None) -> PlanResult:
    """把某一天的訊號轉成委託單。純函式：不讀寫任何帳本、不打API。

    account：需要有 max_loss_pct / max_position_pct / max_holdings_count
    （即 ledger_store.Account）。
    positions：目前持倉（performance.Position），用來決定賣出股數、以及
    一筆買單算「新開倉」還是「加碼」。
    position_stops：{代號: 停損價}，目前持倉各自的停損價（由呼叫端從成交
    紀錄取最後一次買進的 planned_stop_loss）。有帶的話，收盤跌破停損價就
    出場——見模組 docstring 的「停損出場」。不帶＝只有 SOP 訊號會出場，
    那是 2026-12-20 之前的行為，部位大小的依據會變成虛構的。
    pending_codes：目前還有**在途委託**（下了還沒成交，例如漲跌停鎖住順延中）
    的代號。這些檔這天不再下新單——鎖住期間訊號天天都還在，不擋的話買單會
    每天再下一張、解鎖那天一次成交好幾筆（部位變成原本規劃的好幾倍），賣單
    則會在 FIFO 配對時變成超賣。
    lot_mode：不傳就從 paper_trading.yaml 的 lot_handling.mode 讀（設定檔
    是單一來源，呼叫端不要各自寫死）。
    min_momentum_rank：相對強度門檻。0.3＝只有當天動能排名**前30%**的標的
    才准買進（母體是整個股票池，不是買進候選）。None＝不篩，零行為變更。
    來源是2026-12-26課程「挑技術面最強勢的領漲股」；這是**門檻**不是排序，
    跟 priority.sort_key="momentum_20d" 是兩回事（那個只決定誰先拿到空位，
    弱勢股照買）。只擋買進不擋賣出——跟流動性門檻同一個設計。
    trial_codes：目前持倉裡屬於**試單**的代號。這些部位多一條出場路徑：當天
    row.trial_exits 有任一條成立就全部出場，而且當天不買回（試單訊號會連續
    好幾天都在，同一天賣掉又買回只是白繳成本）。不傳＝不套用，零行為變更。
    trial_pct：試單買進的單檔部位上限（占淨值）。只會比帳戶上限更緊，不會放寬；
    管的是「買完之後的總部位」，所以試單訊號連續出現也疊不上去。單筆風險與現金
    限制照舊。None＝試單跟波段用同一個上限，零行為變更。
    priority：{"sort_key": ..., "descending": ...}，同日訊號搶空位時的排序
    依據。不傳就從 trading_rules.yaml 的 priority 讀（設定檔是單一來源，
    跟 lot_mode / min_stop_distance_pct 同一個做法）。回測要跑排序對照時
    由呼叫端傳入，不改設定檔——設定檔改掉的話對照組就不可重現了。
    min_stop_distance_pct：不傳就從 trading_rules.yaml 的
    risk_guard.min_stop_distance_pct 讀（同上，設定檔是單一來源）。停損價離
    進場價太近的候選會被刷掉、記成 stop_too_close——跟「根本沒停損價」的
    invalid_stop_loss 分開記，報告才看得出是哪一種。

    現金與持股檔數是**邊配邊扣**的：同一天多筆買訊時，前面的單吃掉現金與
    空位之後，後面的單要用剩下的額度算。不這樣做的話同一天每筆都用同一個
    現金餘額試算，加起來會超買。排序由 position_sizing.prioritize_candidates
    決定（依 trading_rules.yaml 的 priority）。
    """
    if lot_mode is None:
        lot_mode = PAPER_TRADING["lot_handling"]["mode"]
    if min_stop_distance_pct is None:
        min_stop_distance_pct = TRADING_RULES["risk_guard"]["min_stop_distance_pct"]
    if priority is None:
        priority = _PRIORITY

    held = {p.code: p for p in positions}
    stops = position_stops or {}
    pending = pending_codes or set()
    trials = trial_codes or set()
    trial_exited = set()
    result = PlanResult()

    # --- 賣出：①收盤跌破停損價 或 ②訊號轉為賣出減碼 -> 全部出場
    #     兩個條件同一天都成立時只下一張單，理由記「停損出場」——風險控制的
    #     優先序高於結構判讀，而且兩者的動作與價格完全一樣。
    #     ③試單部位的出場條件成立。排在最後：①②本來就會出場的不記成試單出場，
    #     「試單出場」的筆數才等於這條規則真正多出來的出場。
    for row in signals:
        if row.code not in held or row.code in pending:
            continue
        stop = stops.get(row.code)
        hit_stop = stop is not None and row.close <= stop
        hit_trial = row.code in trials and bool(row.trial_exits)
        if hit_trial:
            trial_exited.add(row.code)
        if hit_stop:
            reason = STOP_EXIT_REASON
        elif row.signal in SELL_SIGNALS:
            reason = row.signal
        elif hit_trial:
            reason = f"{TRIAL_EXIT_REASON}({'+'.join(row.trial_exits)})"
        else:
            continue
        detail = row.entry_reason_detail
        if hit_stop:
            detail = f"收盤 {row.close:.2f} 跌破停損價 {stop:.2f}｜{detail}"
        result.orders.append(Order(
            account_id=account.account_id, code=row.code, side="賣",
            signal_date=as_of_date, entry_reason=reason,
            entry_reason_detail=detail,
            requested_shares=held[row.code].shares,
            universe_version=universe_version,
        ))

    # --- 買進／加碼
    # 流動性門檻只擋買進，不擋賣出：已經持有的部位變得沒量時，還是得讓它
    # 出場（出不掉是 fill_rules 那層的事，不是這裡把它變成不准賣）。
    momentum_floor = (None if min_momentum_rank is None
                      else momentum_cutoff(signals, min_momentum_rank))
    buy_rows = []
    for row in signals:
        if row.signal not in BUY_SIGNALS:
            continue
        if row.code in pending:
            result.skipped.append({
                "code": row.code, "signal": row.signal,
                "binding_constraint": "pending_order",
                "reasons": ["這檔還有在途委託（下了還沒成交），成交前不再下單"],
                "priority_rank": None,
            })
            continue
        if row.code in trial_exited:
            result.skipped.append({
                "code": row.code, "signal": row.signal,
                "binding_constraint": "trial_exit",
                "reasons": ["試單出場條件今天成立，當天不買回"],
                "priority_rank": None,
            })
            continue
        if momentum_floor is not None and row.momentum_20d < momentum_floor:
            result.skipped.append({
                "code": row.code, "signal": row.signal,
                "binding_constraint": "momentum_rank",
                "reasons": [f"20日動能 {row.momentum_20d:.2%} 低於當天前"
                            f"{min_momentum_rank:.0%} 的門檻 {momentum_floor:.2%}"],
                "priority_rank": None,
            })
            continue
        if row.avg_trade_value_20d < _MIN_AVG_TRADE_VALUE:
            result.skipped.append({
                "code": row.code, "signal": row.signal,
                "binding_constraint": "liquidity",
                "reasons": [f"20日均成交值 {row.avg_trade_value_20d:,.0f} 低於門檻 "
                            f"{_MIN_AVG_TRADE_VALUE:,.0f}"],
                "priority_rank": None,
            })
            continue
        buy_rows.append(row)
    if not buy_rows:
        return result

    sort_key = priority["sort_key"]
    if sort_key not in _SORT_VALUE_GETTERS:
        raise KeyError(
            f"priority.sort_key={sort_key!r} 不是認得的排序依據，"
            f"可用的有 {sorted(_SORT_VALUE_GETTERS)}")
    get_sort_value = _SORT_VALUE_GETTERS[sort_key]
    ranked = prioritize_candidates(
        [{"row": r, sort_key: get_sort_value(r)} for r in buy_rows],
        sort_key=sort_key, descending=priority["descending"],
    )

    remaining_cash = cash
    holdings_count = len(held)
    for candidate in ranked:
        row: SignalRow = candidate["row"]
        is_add = row.code in held
        sizing_account = account
        if trial_pct is not None and row.trial_entry:
            sizing_account = replace(account, max_position_pct=min(
                account.max_position_pct, trial_pct))
        sized = calc_position_size(
            equity=equity, entry_price=row.close, stop_loss=row.stop_loss,
            cash_available=remaining_cash,
            # 加碼不受持股檔數上限限制（部位已經存在，不會多占一個空位）。
            # calc_position_size() 的 docstring 要求呼叫端自己處理這件事，
            # 傳 0 就是「這筆不檢查檔數」。
            current_holdings_count=0 if is_add else holdings_count,
            account=sizing_account, lot_mode=lot_mode,
            min_stop_distance_pct=min_stop_distance_pct,
            # 單檔部位上限要扣掉已持有市值，管的是「加完之後的總部位」。
            # 不傳這個的話同一檔連續加碼可以疊到遠超過上限（2026-12-19
            # 回測實測：2303 加碼19次、累計230萬，帳戶只有100萬）。
            existing_position_value=(held[row.code].shares * row.close) if is_add else 0.0,
        )
        if not sized.approved:
            result.skipped.append({
                "code": row.code, "signal": row.signal,
                "binding_constraint": sized.binding_constraint,
                "reasons": sized.reasons, "priority_rank": candidate["priority_rank"],
            })
            continue

        result.orders.append(Order(
            account_id=account.account_id, code=row.code, side="買",
            signal_date=as_of_date, entry_reason=row.signal,
            entry_reason_detail=row.entry_reason_detail,
            planned_stop_loss=row.stop_loss, requested_shares=sized.shares,
            priority_rank=candidate["priority_rank"],
            priority_reason=candidate["priority_reason"],
            universe_version=universe_version, trial_entry=row.trial_entry,
        ))
        remaining_cash -= row.close * sized.shares
        if not is_add:
            holdings_count += 1

    return result


def _is_etf(code: str) -> bool:
    """代號以 00 開頭視為 ETF/ETN（見模組 docstring）。只影響證交稅率。"""
    return str(code).startswith("00")


def execute_orders(orders: List[Order], trading_dates: List[date],
                    price_lookup: PriceLookup,
                    is_halted: Optional[HaltLookup] = None,
                    costs: Dict = COSTS,
                    fill_mode: Optional[str] = None) -> List[Fill]:
    """把委託單送進成交規則，成交的轉成 Fill（含滑價/手續費/證交稅）。

    會就地更新每張 Order 的 status 與 defer_reason——沒成交的單之後要能被
    稽核「為什麼沒成交」（漲停鎖死被取消？跌停順延？），不是靜默消失。

    costs：滑價/費率設定，預設讀 trading_costs.yaml。回測要跑滑價情境時
    （0 / 0.1% / 0.3%）把改過 slippage.pct 的 dict 傳進來，不要去改設定檔。
    fill_mode：不傳就走 paper_trading.yaml 的 fill_price.mode。

    價格一律來自 price_lookup（實際、未還原價）——訊號可以用還原價，成交
    與損益不行。
    """
    fills = []
    for order in orders:
        outcome = resolve_fill(
            order.code, order.side, order.signal_date, trading_dates, price_lookup,
            is_halted=is_halted, mode=fill_mode,
        )
        order.status = outcome.status
        order.defer_reason = outcome.defer_reason or ""
        if not outcome.filled:
            continue

        price, slippage_amount = apply_slippage(
            outcome.fill_price, order.requested_shares, order.side, costs)
        fee = calc_fee(price, order.requested_shares, costs)
        tax = 0.0
        if order.side == "賣":
            tax = calc_sell_tax(price, order.requested_shares, is_etf=_is_etf(order.code),
                                 # 盤後定價不可能當天買當天賣（見模組 docstring 簡化②）
                                 is_day_trade=False, costs=costs,
                                 trade_date=outcome.fill_date)
        fills.append(Fill(
            account_id=order.account_id, code=order.code, side=order.side,
            price=price, shares=order.requested_shares, fill_date=outcome.fill_date,
            fee=fee, tax=tax, source="system",
            planned_stop_loss=order.planned_stop_loss if order.side == "買" else None,
            exit_reason=order.entry_reason if order.side == "賣" else "",
            order_id=order.id, universe_version=order.universe_version,
            slippage_amount=slippage_amount, trial_entry=order.trial_entry,
        ))
    return fills

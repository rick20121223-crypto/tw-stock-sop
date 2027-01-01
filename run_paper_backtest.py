"""紙上交易回測主程式：逐交易日回放 SOP 訊號，走 paper_engine 的委託/成交
流程，再用 performance 算績效。

跟既有兩支回測的分工：
    backtest_signal_log.py  只量測 data/signal_log.csv 裡真的跑過的訊號，
                            歷史長度受限於系統上線時間
    historical_backtest.py  長期(週+日)訊號 → 未來N個交易日報酬，**不開倉**
                            （沒有部位、現金、成本的概念）
    這支                    真的開倉：訊號→停損價→股數→成交→手續費/證交稅
                            →FIFO配對→已實現損益→放行門檻
前兩支量的是「訊號有沒有鑑別力」，這支量的是「照這套規則實際操作會怎樣」。

兩種股票池（--universe）：
    core       stock_core.STOCK_NAME_MAP 的核心持股（預設）。**有存活者偏誤**：
               這批是現在已經持有、多半已經賺錢的股票，不是當時隨機抽樣的
               股票池。它能回答「這套判讀在這批股票上做了什麼」，不能回答
               「這套判讀準不準」。
    liquidity  回測起日當天的流動性前N名（上市）。中性股票池，用來回答前者
               回答不了的那個問題。
               ⚠️ 只取上市：TPEx 的 open API 沒有歷史日期參數，不管給什麼
               as_of 都只回「呼叫當下」的快照，混進去等於把「現在才紅的
               上櫃股」放進過去（見 build_liquidity_universe 的 include_tpex）。
               ⚠️ 股票池是在**起日**決定的、整段不換股。真實操作會定期換股，
               這裡不模擬——所以它解掉的是「挑股票的存活者偏誤」，沒解掉
               「池子本身隨時間漂移」。
               名單存檔在 data/backtest_universe_liquidity_top{N}_{起日}.csv
               並進版控，重跑**一律讀那一份**，不會重建（要重建得明確下
               --rebuild-universe-snapshot）。2026-12-25 之前沒有這份檔案、
               as_of 又跟著預設的 start=None 變成「今天」，等於拿當下的熱門股
               去跑幾年前的回測——釘回起日之後 100 檔只剩 40 檔重疊。

兩種模式（刻意分開、報告也分開出）：
    long_only   週+日。只需要 FinMind，可回溯數年。
    full_mtf    週+日+60分+5分。分K來自 data/intraday_60|5/ 封存檔，回溯
                深度受限於封存起點（目前四週期齊備約從 2026-03-23 起）。
⚠️ 兩種模式的樣本期間不同，數字**不可以並排比較**——所以報告分檔輸出，
不混成同一張表。

情境參數（都不是「選一個值 commit 進設定檔」，是跑多組出敏感度表）：
    --stop-scenario   停損用哪條日線防守均線（sop_rules.yaml 的
                      failure_exit.stop_loss_ma.日.scenarios）
    --slippage        滑價 pct（見 trading_costs.yaml 的 slippage 註解：
                      盤後定價模式下 0 是正確值，其他值是壓力情境）

價格口徑（兩種價格各司其職，這是刻意的）：
    訊號　　用**還原權息**價。除權息會在價格序列留下向下缺口，均線/MACD/KD
            的窗口只要跨過除息日就會失真，用未還原價回測等於在量一個被缺口
            污染的訊號。
    成交損益用**未還原**（實際）價。那才是當時真的能成交的價格，手續費與
            證交稅也是照實際價收的。
    停損價　從還原價算出來（均線在還原序列上）之後，除以 as_of 當天的
            adj_factor 換算回實際尺度——position_sizing 是用「進場價到停損價
            的距離」反推股數，兩個價格必須在同一個尺度上。
  ⚠️ 線上通知與 Dashboard **維持未還原**（2026-12-19 使用者決定），所以回測
     訊號與線上訊號對配息股會不一樣。差異幅度用 --measure-price-basis-diff
     量出來，寫在報告的限制欄位，不要用猜的。

已知限制（會寫進報告，不要事後才發現）：
  - 還原涵蓋除權息＋分割/面額變更＋減資三種事件（2026-12-25 補上後兩種，
    見 backtest/data_fetch.py）。三個資料集都沒涵蓋的殘餘斷層仍由
    detect_price_gaps() 抓出來列限制。現金減資的「退還現金」那部分只當成
    價格連續性處理、沒算成報酬，對有現金減資的個股含息報酬會略為低估。
  - 賣出減碼＝全部出場、不模擬當沖（見 paper_engine 模組 docstring）。
  - 合格性只做了流動性門檻。處置股/全額交割股/新股上市未滿N日三項沒做
    （資料來源還沒接，見 eligibility.py 開頭）。core 清單看不出差別，
    liquidity 清單下會讓回測買到當時實際上買不到或不該買的股票，方向是
    讓回測變好看。
  - 現金當天回補：盤後定價成交當天就把賣出價款算回現金，沒有模擬 T+2
    交割。對「同一天賣掉A再買B」的情形會比實際寬鬆。
  - 只對現在的觀察清單回測，有存活者偏誤（跟 historical_backtest.py 同一個
    性質，見該檔 docstring）。

用法：
    python3 run_paper_backtest.py --mode full_mtf
    python3 run_paper_backtest.py --mode long_only --start 2024-01-01 --stop-scenario all
    python3 run_paper_backtest.py --mode long_only --universe liquidity --stop-scenario MA35 \\
        --train 2023-01-01:2024-12-31 --test 2025-01-01:2026-12-24
"""

import argparse
import concurrent.futures
import os
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

import paper_engine as pe
from ledger_store import Account
from multi_timeframe_check import evaluate_as_of, load_frames, timeframe_status
from performance import (
    COSTS,
    Fill,
    exposure_matched_return,
    exposure_series,
    price_on_or_before,
    check_live_trading_gate,
    compute_daily_equity,
    compute_realized_drawdown_pct,
    compute_positions,
    compute_stats,
    match_fifo,
    max_drawdown_from_equity,
)
from performance import TRADING_RULES
from sop_decision import (_RULES_PATH, RULES, TRIAL_EXIT_KEYS, classify_final,
                          trial_exit_triggers)
from stock_core import STOCK_NAME_MAP, unique_watchlist

OUTPUT_DIR = Path(__file__).parent / "backtest" / "output" / "paper_backtest"
SNAPSHOT_DIR = Path(__file__).parent / "data"

# 回測預設起日。fetch_start 與 liquidity 股票池的 as_of **共用這一個常數**——
# 修正前 fetch_start 寫死 "2023-01-01"、股票池 as_of 吃 `start`（預設 None →
# 變成「今天」），兩邊會漂開，結果是拿 2026 年 12 月的熱門股去跑 2023 年起的
# 回測（前視偏誤，方向剛好讓回測變好看）。
DEFAULT_START = "2023-01-01"

# 指標暖身：日線 MA240 要 240 個交易日，多抓一段緩衝確保回測窗口第一天就有
# 完整的指標歷史（沿用 historical_backtest.WARMUP_CALENDAR_DAYS 的理由與值）。
WARMUP_CALENDAR_DAYS = 420

# full_mtf 的分K來自封存檔，比日線短很多。預設起點留空＝由資料自己決定
# （哪一天開始四週期都齊備，就從那天開始），不要寫死一個會過期的日期。
MODES = ("long_only", "full_mtf")

# None＝sop_rules.yaml 的 default 那條。逐日判讀快取會把每一條的停損價都算好
# （只是多讀幾個均線欄位），這樣跑多組情境時判讀不必重算。
STOP_SCENARIOS = [None] + list(
    RULES["entry_rules"]["trial"]["failure_exit"]["stop_loss_ma"]["日"]["scenarios"])


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=MODES, default="full_mtf")
    p.add_argument("--universe", choices=("core", "liquidity"), default="core",
                    help="core=核心持股(有存活者偏誤)；liquidity=回測起日的流動性前N名(中性)")
    p.add_argument("--universe-top-n", type=int, default=100)
    p.add_argument("--start", default=None, help="回測起日（預設：資料允許的最早一天）")
    p.add_argument("--end", default=None, help="回測迄日（預設：資料最後一天）")
    p.add_argument("--train", default=None, metavar="起日:迄日",
                    help="調參段。跟 --test 各自以初始資金重新開始、不承接部位；"
                         "liquidity 股票池兩段都用同一份快照")
    p.add_argument("--test", default=None, metavar="起日:迄日",
                    help="驗證段。可以只給 --train 或只給 --test，不可跟 --start/--end 併用")
    p.add_argument("--stop-scenario", default="default",
                    help="default / all / MA5 / MA35 / MA120")
    p.add_argument("--slippage", default="0",
                    help="滑價pct，逗號分隔可跑多組，例如 0,0.001,0.003")
    p.add_argument("--initial-capital", type=float, default=1_000_000.0)
    p.add_argument("--signal-price", choices=("adjusted", "raw"), default="adjusted",
                    help="訊號用還原權息價(預設)還是未還原價；成交與損益一律用未還原價")
    p.add_argument("--measure-price-basis-diff", action="store_true",
                    help="同一組as_of兩種價格口徑各判讀一次，量出分類不同的比例"
                          "（寫進報告限制欄位；會讓執行時間大約加倍）")
    p.add_argument("--rebuild-universe-snapshot", action="store_true",
                    help="重建 liquidity 股票池快照並寫進 data/（會換掉整個實驗的樣本，"
                          "平常重跑不要下這個）")
    p.add_argument("--priority-sort-key", default=None,
                    choices=tuple(pe._SORT_VALUE_GETTERS),
                    help="同日訊號搶部位空位時的排序依據（預設讀 trading_rules.yaml 的 "
                         "priority.sort_key＝成交值）。momentum_20d＝照20日報酬率排，"
                         "對應2026-12-26課程「挑技術面最強勢的領漲股」")
    p.add_argument("--max-holdings", default=None,
                    help="持股檔數上限，逗號分隔可跑多組（預設讀 trading_rules.yaml 的 "
                         "account_defaults.max_holdings_count＝8）。⚠️ 檔數×max_position_pct"
                         "（0.10）就是理論最大曝險，超過10檔之後綁死的是現金不是檔數")
    p.add_argument("--min-momentum-rank", type=float, default=None,
                    help="相對強度門檻：只買當天20日動能排名前這個比例的標的"
                         "（0.3＝前30%%，母體是整個股票池）。預設不篩。"
                         "對應2026-12-26課程「挑技術面最強勢的領漲股」——"
                         "⚠️這是門檻不是排序，跟 --priority-sort-key 是兩回事")
    p.add_argument("--trial-exit", default=None,
                    help="試單部位套用它自己的出場條件：all，或逗號分隔的 "
                         f"{'/'.join(TRIAL_EXIT_KEYS)}（平台過不去／今開沒站穩／"
                         "日線跌破20MA且大盤偏弱）。預設不套用。波段部位不受影響")
    p.add_argument("--trial-sizing", action="store_true",
                    help="試單買進套用 sop_rules.yaml 的 sizing.trial_pct 當單檔部位上限"
                         "（占淨值）。預設不套用＝試單跟波段用同一個上限")
    p.add_argument("--token", default=None, help="FinMind token（預設讀 FINMIND_TOKEN）")
    return p.parse_args()


def _load_all_frames(watchlist, api_token, fetch_start, end_date, use_intraday,
                      adjusted: bool):
    """每檔抓一次、算一次指標。之後所有 as_of 都只是對這份資料切片
    （見 multi_timeframe_check.evaluate_as_of 的 docstring）。"""
    loaded, errors = {}, {}

    def _one(name, code, market):
        try:
            # as_of_date 帶回測迄日：載入端就不會抓到回測範圍之外的資料，
            # 而且 full_mtf 會走封存檔路徑（不打 Fugle）。
            frames, overrides = load_frames(code, market, api_token, "",
                                             fetch_start, as_of_date=end_date,
                                             adjusted=adjusted)
            if not use_intraday:
                # long_only 模式刻意不看分K。不是靜默丟掉——照樣在資料狀態
                # 裡標示原因，否則報告會看起來像「分K剛好都沒資料」。
                frames = {"日": frames["日"]}
                overrides = {
                    tf: timeframe_status(tf, 0, included=False, state="不適用",
                                          reason="long_only 模式只看週+日")
                    for tf in ("60分", "5分")
                }
            return code, name, frames, overrides, None
        except Exception as exc:  # noqa: BLE001
            return code, name, None, None, str(exc)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for code, name, frames, overrides, err in ex.map(lambda w: _one(*w), watchlist):
            if err:
                errors[code] = err
            else:
                loaded[code] = {"name": name, "frames": frames, "overrides": overrides}
    return loaded, errors


def _load_raw_daily(codes, api_token, fetch_start, end_date) -> dict:
    """成交與損益要用的**未還原**日線。

    不是多打一次 API：fetch_adjusted_daily() 內部就是先呼叫 fetch_raw_daily()
    再套除權息比例，而 fetch_raw_daily() 會把結果落地成 backtest/cache/ 的
    CSV，所以這裡是快取命中。
    """
    from backtest.data_fetch import fetch_raw_daily

    out = {}
    for code in codes:
        df = fetch_raw_daily(code, "TW", fetch_start, end_date, api_token)
        if not df.empty:
            out[code] = df
    return out


BENCHMARK_CODE = "0050"


def _benchmark_prices(api_token, fetch_start, end_date) -> dict:
    """0050 的 (日期, 收盤價) 序列，含息與純價格各一份。

    含息（總報酬）才是「不選股、就買0050」真正會拿到的報酬——除息日的向下
    缺口用 fetch_total_return_daily() 補回來（那個函式的 docstring 明寫它只
    用於這種對照，不是個股訊號用的還原股價）。純價格那份只是給你對照看
    「其中有多少是配息貢獻的」，所以不含息，但**一樣要做分割/減資的單位
    換算**（fetch_continuity_adjusted_daily）——0050 跨過 2025-06-18 的 1:4
    分割，不換算的話那欄會是 -19.41%，印在含息 +258% 旁邊剛好是「照字面看
    就會錯」的數字。

    ⚠️ 這個比較**對策略不利**，而且是刻意的：回測這邊的部位不會收到股利
    （performance.compute_pending_dividend_cash() 還沒接進引擎），卻要跟
    一個含息的0050比。放行門檻寧可保守——打不贏一個被高估的對手，不代表
    真的打不贏；打得贏才有意義。
    """
    from backtest.data_fetch import (fetch_continuity_adjusted_daily,
                                     fetch_total_return_daily)

    def _series(df):
        if df.empty:
            return []
        return [(date.fromisoformat(str(d)[:10]), float(c))
                for d, c in zip(df["date"], df["close"])]

    return {
        "total_return": _series(fetch_total_return_daily(
            BENCHMARK_CODE, "TW", fetch_start, end_date, api_token)),
        "price_only": _series(fetch_continuity_adjusted_daily(
            BENCHMARK_CODE, "TW", fetch_start, end_date, api_token)),
    }


def _trading_dates(loaded, start, end):
    """所有個股日線交易日的聯集（排序）。用聯集不是交集：某檔停牌/剛上市
    不該讓整個回測少掉那一天。"""
    days = set()
    for info in loaded.values():
        col = info["frames"]["日"]["date"].astype(str).str[:10]
        days.update(col.tolist())
    days = sorted(d for d in days if (not start or d >= start) and (not end or d <= end))
    return days


def _price_lookup_from(raw_daily):
    """(code, date) -> {open, close, prev_close}，一律用未還原（實際）價。
    順便把 20 日均成交值算好——那是 trading_rules.yaml 的 priority.sort_key
    指定的排序依據（同日訊號數超過現金/空位時誰優先），直接用日線的
    close x volume 滾動平均，不要拿收盤價之類的代理值湊。"""
    tables = {}
    for code, df in raw_daily.items():
        t = pd.DataFrame({
            "day": df["date"].astype(str).str[:10],
            "open": df["open"].astype(float),
            "close": df["close"].astype(float),
        })
        t["prev_close"] = t["close"].shift(1)
        volume = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0).values
        t["avg_trade_value_20d"] = (
            pd.Series(t["close"].values * volume).rolling(20, min_periods=1).mean().values)
        tables[code] = {row.day: row for row in t.itertuples(index=False)}

    def lookup(code, d):
        row = tables.get(code, {}).get(str(d)[:10])
        if row is None or pd.isna(row.prev_close):
            return None
        return {"open": float(row.open), "close": float(row.close),
                "prev_close": float(row.prev_close)}

    return lookup, tables


def _adj_factor(df_day_slice) -> float:
    """as_of 當天這一列的 adj_factor。還原價除以它就換回實際尺度。

    為什麼夠用（不必逐 as_of 重新還原）：fetch_adjusted_daily 給的
    adj_factor(t) = 「t 之後所有除權息比例的連乘」。把整段抓到迄日的還原序列
    切到 as_of，每一列相對「只套用 as_of 以前事件」的正確還原值，剛好都差同
    一個常數 = adj_factor(as_of)。而判讀結論對「整條序列乘上一個常數」是不變
    的（test_price_basis.py 實測 60 組驗證過），所以訊號可以直接用切片，只有
    要拿出「價位本身」時（停損價）才需要除掉那個常數。
    未還原資料（market!="TW" 或沒有除權息）沒有這個欄位，回 1.0。
    """
    if "adj_factor" not in df_day_slice.columns:
        return 1.0
    value = df_day_slice.iloc[-1]["adj_factor"]
    return float(value) if pd.notna(value) and value else 1.0


def _replay(dates, signals_for, price_lookup, account, initial_capital: float,
             costs: dict, universe_version: str = "",
             priority: dict = None, min_momentum_rank: float = None,
             trial_exit: bool = False, trial_pct: float = None) -> dict:
    """逐日回放：①算當下淨值 ②取這天的訊號 ③下單 ④**只用「到今天為止」的
    交易日**去試成交 ⑤成交當天入帳 ⑥記下當天收盤後的淨值快照。

    為什麼成交日要夾在今天以內：fill_rules 的順延策略會往後掃交易日清單，
    把整份清單餵進去的話，漲停鎖住的買單會回傳一個**未來**的 fill_date，
    而呼叫端當場就扣現金、算進持倉——訊號日的淨值、單檔部位上限、FIFO 配對
    全都含了一筆還沒發生的成交。改成每天只給 dates[:i+1]，成交日就不可能
    晚於今天；沒成交的單留在 pending 裡，明天帶著**同一張單**再試一次
    （順延次數的語意不變：候選日仍是從 signal_date 起算，每天重新解析一次
    只是把窗口放寬一天）。

    淨值快照記在**當天成交之後**。記在成交之前的話整條曲線差一天，而且
    最後一天的成交完全不算進期末淨值——每日淨值口徑的回撤（放行門檻用的
    那個）要從這條曲線算，時點必須對。

    signals_for(as_of) -> List[SignalRow]：這天各標的的判讀。判讀怎麼來
    不是這個函式的事（run() 負責），分開才測得到回放本身。
    """
    cash = initial_capital
    all_fills: list = []
    exit_reasons: dict = {}
    skipped_counts: dict = {}
    daily: list = []
    pending: list = []  # 下了還沒成交的委託，跨日帶著走
    cancelled = 0       # 買單順延次數用完被取消的張數

    def _close(code, d):
        """compute_daily_equity() 要的是「只回收盤價」的 lookup，跟
        fill_rules 那個回 dict 的簽名不同（見 performance.py 的提醒）。"""
        px = price_lookup(code, d)
        return px["close"] if px else None

    for i, as_of in enumerate(dates):
        day = date.fromisoformat(as_of)
        positions = compute_positions(all_fills)
        equity = compute_daily_equity(account.account_id, initial_capital, cash,
                                       positions, _close, day).total_equity

        # 在途買單已經講好要花的錢，不能讓今天的新單再用一次（兩張都成交時
        # 現金會變負）。用當天收盤價估——那正是盤後定價模式的成交價。
        reserved = sum((_close(o.code, as_of) or 0.0) * o.requested_shares
                        for o in pending if o.side == "買")

        plan = pe.plan_orders(day, account, equity, max(cash - reserved, 0.0),
                               positions, signals_for(as_of),
                               universe_version=universe_version,
                               position_stops=_position_stops(all_fills, positions),
                               pending_codes={o.code for o in pending},
                               priority=priority,
                               min_momentum_rank=min_momentum_rank,
                               trial_codes=_trial_codes(all_fills) if trial_exit else None,
                               trial_pct=trial_pct)
        for sk in plan.skipped:
            key = sk["binding_constraint"]
            skipped_counts[key] = skipped_counts.get(key, 0) + 1

        orders = pending + plan.orders
        fills = pe.execute_orders(orders, [date.fromisoformat(d) for d in dates[:i + 1]],
                                   price_lookup, costs=costs)
        for f in fills:
            gross = f.price * f.shares
            cash += (-gross - f.fee) if f.side == "買" else (gross - f.fee - f.tax)
            if f.side == "賣":
                exit_reasons[f.exit_reason] = exit_reasons.get(f.exit_reason, 0) + 1
        all_fills.extend(fills)
        # deferred＝還在等（跌停/漲停/當天沒價），明天再試；cancelled＝買單
        # 順延次數用完，丟掉不再追——但要數出來，不然那些單會在報告裡
        # 無聲消失（修正前根本沒有「取消」這回事，鎖幾天都會在未來某天成交）
        cancelled += sum(1 for o in orders if o.status == "cancelled")
        pending = [o for o in orders if o.status == "deferred"]

        daily.append(compute_daily_equity(account.account_id, initial_capital, cash,
                                           compute_positions(all_fills), _close, day))

    return {"fills": all_fills, "daily": daily, "cash": cash,
            "exit_reasons": exit_reasons, "skipped": skipped_counts,
            "cancelled": cancelled, "pending_at_end": len(pending)}


def prepare_context(mode: str, api_token: str, start: str, end: str,
                     signal_price: str = "adjusted", measure_basis_diff: bool = False,
                     universe: str = "core", universe_top_n: int = 100,
                     trial_exit: bool = False, universe_as_of: str = None) -> dict:
    """載入資料 ＋ 建好所有情境共用的東西，回傳一個可重複使用的 ctx。

    為什麼要分出來：訊號判讀跟 --stop-scenario / --slippage **完全無關**
    （情境只決定 stop_loss_price() 讀哪一欄均線、滑價只進 costs），但原本
    每一組情境都呼叫一次 run()，就把 evaluate_as_of() 整個重算一遍——
    3個停損情境×3組滑價＝同一份判讀算9遍（流動性前100那份單趟實測約45分鐘，
    9遍就是7小時）。ctx 讓判讀只算一次（`signal_rows` 逐日落快取），
    各情境只重放。

    ⚠️ 一個 ctx 綁定一組 (mode, universe, start, end, signal_price)。換任何
    一項都要重建，不要共用——那幾項會改變判讀本身。

    universe_as_of：liquidity 快照的日期，不給就是 start。分段回測的驗證段
    起日比較晚，但要沿用同一份快照，所以由呼叫端指定。
    """
    watchlist = _build_watchlist(universe, universe_top_n, universe_as_of or start)
    if not watchlist:
        raise RuntimeError(f"股票池是空的（universe={universe}）——"
                            "流動性清單可能是因為起日不是交易日、或 TWSE API 當下不可用")
    fetch_start = None
    if start:
        fetch_start = (date.fromisoformat(start) - timedelta(days=WARMUP_CALENDAR_DAYS)).isoformat()
    fetch_start = fetch_start or DEFAULT_START

    use_adjusted = signal_price == "adjusted"
    loaded, errors = _load_all_frames(watchlist, api_token, fetch_start, end,
                                       use_intraday=(mode == "full_mtf"),
                                       adjusted=use_adjusted)
    if not loaded:
        raise RuntimeError(f"沒有任何一檔載入成功：{errors}")

    # 成交與損益的價格來源：未還原（實際）價，跟訊號用的序列分開（見模組
    # docstring 的「價格口徑」）。
    raw_daily = _load_raw_daily(list(loaded), api_token, fetch_start, end)
    dates = _trading_dates(loaded, start, end)
    price_lookup, price_tables = _price_lookup_from(raw_daily)

    # 口徑差異量測：同一組 as_of 再用另一種價格口徑判讀一次，數出分類不同的
    # 比例。線上維持未還原、回測用還原，這個數字就是「回測結論能不能外推到
    # 線上」的誠實度指標，寫進報告限制欄位（不是拿來改線上的）。
    other_loaded = {}
    if measure_basis_diff:
        other_loaded, _ = _load_all_frames(watchlist, api_token, fetch_start, end,
                                            use_intraday=(mode == "full_mtf"),
                                            adjusted=not use_adjusted)

    # 還原之後仍然存在的單日跳空：TaiwanStockDividendResult 只涵蓋除權除息，
    # 減資造成的斷層還原不掉，會在指標上變成一個假的暴漲/暴跌。抓出來列進
    # 報告限制，不自動排除那些日期——排除要先知道那到底是不是減資，而我們
    # 手上沒有減資資料（見 backtest/data_fetch.py 開頭的限制說明）。
    price_gaps = []
    if use_adjusted:
        from backtest.data_fetch import detect_price_gaps

        for code, info in loaded.items():
            flagged = detect_price_gaps(info["frames"]["日"])
            for _, row in flagged.iterrows():
                day = str(row["date"])[:10]
                if (not start or day >= start) and (not end or day <= end):
                    price_gaps.append((code, day, float(row["pct_change"])))

    # 只有要跑試單出場時才抓大盤（沒開的話不多一個會失敗的資料來源）
    market_weak = _load_market_weak(dates) if trial_exit else None

    return {
        "mode": mode, "universe": universe, "signal_price": signal_price,
        "market_weak": market_weak,
        "measure_basis_diff": measure_basis_diff,
        "loaded": loaded, "other_loaded": other_loaded, "errors": errors,
        "dates": dates, "price_lookup": price_lookup, "price_tables": price_tables,
        "price_gaps": price_gaps,
        "benchmark": _benchmark_prices(api_token, fetch_start, end),
        # 逐日判讀快取：as_of -> [{code,name,signal,close,stops,turnover,detail}]
        # stops 是**所有**停損情境各自的價位（已換回實際尺度），這樣第二組
        # 情境才不用重算判讀。
        "signal_rows": {},
        "data_gaps": 0, "basis_same": 0, "basis_diff": 0,
    }


def _signal_rows(ctx: dict, as_of: str) -> list:
    """某一天所有標的的判讀，落快取。回傳的是「跟情境無關」的中間格式，
    由 run() 依停損情境挑出對應的停損價再組成 pe.SignalRow。"""
    if as_of in ctx["signal_rows"]:
        return ctx["signal_rows"][as_of]

    price_lookup = ctx["price_lookup"]
    rows = []
    for code, info in ctx["loaded"].items():
        try:
            result = evaluate_as_of(info["frames"], as_of, "TW", info["overrides"],
                                     include_dataframes=True)
        except ValueError:
            continue  # 這檔在這個 as_of 還沒有任何日K（例如晚上市）
        if str(result["資料日期"])[:10] != as_of:
            continue  # 這檔當天沒交易（停牌/還沒上市），不是新的判讀
        if result["資料不足但書"]:
            ctx["data_gaps"] += 1

        actual = price_lookup(code, as_of)
        if actual is None:
            continue  # 沒有實際價就沒辦法下單（第一根K棒沒有前收）

        day_slice = result["原始資料"]["日"]
        factor = _adj_factor(day_slice)
        signal = classify_final(result["最終建議"])

        if ctx["measure_basis_diff"] and code in ctx["other_loaded"]:
            other = ctx["other_loaded"][code]
            try:
                other_result = evaluate_as_of(other["frames"], as_of, "TW",
                                               other["overrides"])
            except ValueError:
                other_result = None
            if other_result is not None:
                if classify_final(other_result["最終建議"]) == signal:
                    ctx["basis_same"] += 1
                else:
                    ctx["basis_diff"] += 1

        # 停損價在還原序列上算出來之後換回實際尺度，才跟進場價同一個單位
        # （position_sizing 用兩者的距離反推股數）
        stops = {}
        for scenario in STOP_SCENARIOS:
            value = pe.stop_loss_price(day_slice, scenario)
            stops[scenario] = None if value is None else value / factor

        rows.append({
            "code": code, "name": info["name"], "signal": signal,
            # 收盤價用實際價，不是還原價——下單金額與損益都照實際價算
            "close": float(actual["close"]),
            "stops": stops,
            "turnover": _avg_trade_value(ctx["price_tables"], code, as_of),
            # day_slice 已經被 evaluate_as_of 切到 as_of，所以這裡天生沒有前視
            "momentum": _momentum_20d(day_slice),
            "detail": result["最終建議"],
            # 跟 notify_email 同一個定義：日線是試單、而且沒被其他週期否決
            "trial": signal == "買進" and result["各週期明細"]["日"]["試單"],
            "trial_exits": (() if ctx["market_weak"] is None else
                            trial_exit_triggers(day_slice, ctx["market_weak"][as_of])),
        })
    ctx["signal_rows"][as_of] = rows
    return rows


def run(mode: str, api_token: str, start: str, end: str, stop_scenario, slippage_pct: float,
        initial_capital: float, signal_price: str = "adjusted",
        measure_basis_diff: bool = False, universe: str = "core",
        universe_top_n: int = 100, ctx: dict = None,
        priority_sort_key: str = None,
        max_holdings_count: int = None,
        min_momentum_rank: float = None,
        trial_exit: tuple = (), trial_pct: float = None) -> dict:
    """跑一組情境。ctx 不給就自己建一份（單組情境時這樣最簡單）；要跑多組
    情境的呼叫端請自己 prepare_context() 一次、每組都傳同一個 ctx 進來，
    否則同一份判讀會被重算 N 遍（見 prepare_context 的 docstring）。"""
    if ctx is None:
        ctx = prepare_context(mode, api_token, start, end, signal_price,
                               measure_basis_diff, universe, universe_top_n,
                               trial_exit=bool(trial_exit))
    if trial_exit and ctx["market_weak"] is None:
        raise ValueError("要套用試單出場，但 ctx 沒有載入大盤多空"
                         "（prepare_context 要帶 trial_exit=True）")
    loaded = ctx["loaded"]
    errors = ctx["errors"]
    dates = ctx["dates"]
    price_lookup = ctx["price_lookup"]
    price_gaps = ctx["price_gaps"]

    # 持股檔數上限：不給就用 ledger_store.Account 的預設（＝trading_rules.yaml
    # account_defaults 的 8）。⚠️ 跟 max_position_pct=0.10 有交互作用——檔數×10%
    # 就是理論最大曝險，超過 10 檔之後綁死的會變成現金而不是檔數。
    account_kwargs = {} if max_holdings_count is None else {
        "max_holdings_count": max_holdings_count}
    account = Account(account_id=f"bt_{mode}", label=f"回測({mode})",
                       initial_capital=initial_capital, **account_kwargs)
    costs = {**COSTS, "slippage": {**COSTS.get("slippage", {}), "pct": slippage_pct}}

    def _signals_for(as_of: str) -> list:
        return [pe.SignalRow(code=r["code"], name=r["name"], signal=r["signal"],
                              close=r["close"], stop_loss=r["stops"][stop_scenario],
                              avg_trade_value_20d=r["turnover"],
                              momentum_20d=r["momentum"],
                              entry_reason_detail=r["detail"],
                              trial_entry=r["trial"],
                              trial_exits=tuple(k for k in r["trial_exits"] if k in trial_exit))
                 for r in _signal_rows(ctx, as_of)]

    # 排序依據：不給就用 trading_rules.yaml 的預設（成交值）。跑排序對照時
    # 由這裡傳下去，**不改設定檔**——改掉的話對照組就不可重現了。
    priority = None if priority_sort_key is None else {
        "sort_key": priority_sort_key, "descending": pe._PRIORITY["descending"]}
    replayed = _replay(dates, _signals_for, price_lookup, account, initial_capital, costs,
                        universe_version=_universe_version(mode, universe),
                        priority=priority, min_momentum_rank=min_momentum_rank,
                        trial_exit=bool(trial_exit), trial_pct=trial_pct)
    all_fills = replayed["fills"]
    exit_reasons = replayed["exit_reasons"]
    skipped_counts = replayed["skipped"]
    equity_curve = [(d.equity_date.isoformat(), d.total_equity) for d in replayed["daily"]]
    # 投入比例要用每日快照的 positions_value / total_equity，equity_curve 只留了
    # 淨值、算不出來，所以另外從 daily 取（見 performance.exposure_series）。
    exposure = exposure_series(replayed["daily"])

    closed = match_fifo(all_fills)
    stats = compute_stats(closed)
    final_equity = equity_curve[-1][1] if equity_curve else initial_capital

    # 0050 對照：兩邊都用「同一個視窗內，我的錢變成多少」。
    #
    # ⚠️ 刻意**不用** performance.compare_to_benchmark()。它的 portfolio_return
    # 是「已實現損益 / 各筆進場成本的總和」，資金反覆使用時分母會把同一筆錢
    # 重複計算很多次（本回測84筆交易7個月，實測算出 +5.37%，而同期帳戶報酬率
    # 是 +61.92%）——它自己的 docstring 就寫了「重疊資金效應未處理，僅供個人
    # 粗略比較」。拿那個數字去跟 0050 比，週轉率越高越吃虧，門檻等於永遠不會
    # 過，而且看起來像是策略不好、不像是口徑不對。它那兩個數字的期間也是
    # 「已平倉交易的首尾」，跟帳戶報酬率的期間對不齊。
    #
    # 帳戶報酬率含閒置現金，這是誠實的：沒投出去的錢也是你的本金，不投就是
    # 一個選擇的結果，不該從分母裡拿掉。
    benchmark = ctx["benchmark"]
    window = (dates[0], dates[-1]) if dates else (None, None)
    portfolio_return = final_equity / initial_capital - 1

    def _benchmark_return(series):
        if not series or not dates:
            return None
        first = price_on_or_before(series, date.fromisoformat(dates[0]))
        last = price_on_or_before(series, date.fromisoformat(dates[-1]))
        if not first or not last:
            return None
        return last / first - 1

    comparison = {
        "window": window,
        "portfolio_return": portfolio_return,
        "benchmark_return": _benchmark_return(benchmark["total_return"]),
        "benchmark_return_price_only": _benchmark_return(benchmark["price_only"]),
        "avg_exposure": (sum(w for _, w in exposure) / len(exposure)) if exposure else None,
        "max_exposure": max((w for _, w in exposure), default=None),
        # 同投入比例的 0050：把「選股能力」與「錢沒投出去」分開（見那個函式）
        "exposure_matched_return": exposure_matched_return(
            exposure, benchmark["total_return"]),
    }
    gate = check_live_trading_gate(
        stats, initial_capital,
        portfolio_return=portfolio_return,
        benchmark_return=comparison["benchmark_return"],
        # 回撤門檻吃每日淨值（含未實現損益）。已實現口徑只在平倉那天才有點，
        # 抱著部位帳面虧多少完全看不到——那正是門檻最該看到的那一段。
        equity_curve=equity_curve,
        benchmark_prices=benchmark["total_return"])
    return {
        "mode": mode, "stop_scenario": stop_scenario, "slippage_pct": slippage_pct,
        # 排序依據要記進結果，報告才分得出「動能排序那一組」是哪一組
        "priority_sort_key": priority_sort_key or pe._PRIORITY["sort_key"],
        "max_holdings_count": account.max_holdings_count,
        "min_momentum_rank": min_momentum_rank,
        "trial_exit": trial_exit,
        "trial_pct": trial_pct,
        "initial_capital": initial_capital,
        "dates": dates, "fills": all_fills, "closed": closed, "stats": stats,
        "gate": gate, "equity_curve": equity_curve, "final_equity": final_equity,
        # 逐日曝險（持股市值÷淨值）。comparison 只放平均/最高兩個純量，逐日
        # 序列留在這裡給報告與事後查核用——值本來就算好了，不是多算一次。
        "exposure": exposure,
        "skipped": skipped_counts, "errors": errors, "data_gaps": ctx["data_gaps"],
        "codes": len(loaded), "signal_price": signal_price,
        "comparison": comparison, "universe": universe,
        "exit_reasons": exit_reasons,
        "basis_same": ctx["basis_same"], "basis_diff": ctx["basis_diff"],
        "price_gaps": price_gaps,
        "cancelled_orders": replayed["cancelled"],
        "pending_at_end": replayed["pending_at_end"],
    }


def _position_stops(fills, positions) -> dict:
    """目前持倉各自的停損價＝該檔**最後一次買進**記錄的 planned_stop_loss。

    為什麼取最後一次：同一檔加碼過的話，最新那次的判斷才是當下的防守位置。
    平倉後再進場也一樣——舊的那筆停損價不該跟著新部位。
    fills 是依日期順序 append 的，所以後面的直接覆蓋前面的。
    """
    held = {p.code for p in positions}
    stops = {}
    for f in fills:
        if f.side == "買" and f.code in held and f.planned_stop_loss is not None:
            stops[f.code] = float(f.planned_stop_loss)
    return stops


def _trial_codes(fills) -> set:
    """目前持倉裡的**試單**部位：這一輪持有期間的每一次買進都是試單。

    只要有一筆波段買進就算波段部位，不分先後：試單後補上波段買進是升級；
    波段部位後來又出現試單訊號加碼，也不能因此被試單的出場條件洗掉。
    """
    shares, trial = {}, {}
    for f in fills:
        if f.side == "買":
            trial[f.code] = f.trial_entry and (not shares.get(f.code) or trial[f.code])
            shares[f.code] = shares.get(f.code, 0) + f.shares
        else:
            shares[f.code] -= f.shares
    return {code for code, n in shares.items() if n and trial[code]}


MARKET_MA = 35
MARKET_SLOPE_LOOKBACK = 3


def _market_weak_by_date(index_df, dates) -> dict:
    """{日期: 大盤是否偏弱}。偏弱＝收盤 < MA35 且 MA35 下彎，跟
    test_exposure_signals_bear_regime.market_regime() 的「空頭」同一個定義。

    dates 裡任何一天算不出來就 raise：fetch_taiex_one_day() 抓取失敗時只回
    None、那天會靜默不見，當成「不偏弱」就等於在最該出場時不出場。
    """
    df = index_df.sort_values("date")
    ma = df["close"].rolling(MARKET_MA).mean()
    previous = ma.shift(MARKET_SLOPE_LOOKBACK)
    weak = (df["close"] < ma) & (ma < previous)
    by_date = {d: bool(w) for d, w, ok in zip(df["date"], weak, previous.notna()) if ok}
    missing = [d for d in dates if d not in by_date]
    if missing:
        raise RuntimeError(f"有 {len(missing)} 個交易日算不出大盤多空（加權指數缺資料"
                           f"或暖身不足）：{missing[:10]}")
    return {d: by_date[d] for d in dates}


def _load_market_weak(dates) -> dict:
    from backtest.taiex import fetch_taiex_history

    # 100 個日曆天 > MA35 + 斜率回看需要的 38 個交易日（含春節長假）
    start = (date.fromisoformat(dates[0]) - timedelta(days=100)).isoformat()
    return _market_weak_by_date(fetch_taiex_history(start, dates[-1]), dates)


def _universe_version(mode: str, universe: str) -> str:
    """每筆 Order/Fill 都會記這個字串（見 ledger_store.Order.universe_version），
    之後才分得出某筆成交是哪一版股票池/哪個模式跑出來的。"""
    # trading_rules.yaml 的 version_tag 描述的是**線上**那份股票池
    # （目前是「v1-固定清單-核心持股」）。universe=core 時回測用的就是它，
    # 帶上去才對得起來；換成 liquidity 時帶著它反而自相矛盾——那筆成交根本
    # 不是從核心持股清單來的。
    if universe == "core":
        tag = TRADING_RULES["stock_pool"]["version_tag"]
        return f"{tag}|backtest:{mode}"
    return f"backtest:{mode}|universe:{universe}"


def liquidity_snapshot_path(as_of: str, top_n: int) -> Path:
    """liquidity 股票池快照的檔名。as_of 進檔名，所以換起日＝換一份檔案、
    不會覆蓋掉別組回測用過的名單。"""
    return SNAPSHOT_DIR / f"backtest_universe_liquidity_top{top_n}_{as_of}.csv"


def _build_liquidity_snapshot(as_of: str, top_n: int) -> Path:
    """打 TWSE API 建一份 liquidity 股票池快照、寫進 data/（進版控）。

    只有 --rebuild-universe-snapshot 會走到這裡。平常重跑一律讀既有檔案——
    不然「同一組 18 個情境」根本不保證跑在同一個股票池上，而且 as_of 一旦
    沒釘好就會用今天的成交值去組幾年前的名單（修正前就是這樣）。
    """
    from backtest.data_fetch import _is_ordinary_stock_code, twse_avg_turnover

    avg, names, used_dates = twse_avg_turnover(as_of=as_of)
    if not used_dates:
        raise RuntimeError(
            f"TWSE 在 {as_of} 之前抓不到任何交易日的成交值，無法建立股票池快照")
    # include_tpex 的那半刻意不做：TPEx 的 open API 沒有歷史日期參數，
    # 不管 as_of 傳什麼都只回「呼叫當下」的快照，混進來就是把「現在才紅的
    # 上櫃股」放進過去（見 build_liquidity_universe 的 include_tpex 說明）。
    avg = avg[[c for c in avg.index if _is_ordinary_stock_code(c)]]
    top = avg.sort_values(ascending=False).head(top_n)

    path = liquidity_snapshot_path(as_of, top_n)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "code": top.index,
        "market": "TW",
        "name": [names.get(c, c) for c in top.index],
        "avg_turnover": top.values,
        "as_of": as_of,
        "trade_dates_used": "|".join(used_dates),
        "source": "TWSE MI_INDEX ALLBUT0999（上市，不含上櫃）",
    }).to_csv(path, index=False, encoding="utf-8")
    return path


def _build_watchlist(universe: str, top_n: int, start: str) -> list:
    """回傳 [(name, code, market), ...]，market 一律 "TW"。"""
    if universe == "core":
        return [(n, c, m) for n, c, m in unique_watchlist(STOCK_NAME_MAP) if m == "TW"]

    # liquidity 一律讀版控裡的快照，**不在這裡重建**。重建要明確下
    # --rebuild-universe-snapshot，因為那會換掉整個實驗的樣本
    # （實測：as_of 從「今天」釘回 2023-01-03，100 檔只剩 40 檔重疊）。
    path = liquidity_snapshot_path(start or DEFAULT_START, top_n)
    if not path.exists():
        raise FileNotFoundError(
            f"找不到股票池快照 {path}。重跑必須用版控裡的同一份名單，不會自動"
            f"重建——要建新的請下 --rebuild-universe-snapshot --start {start or DEFAULT_START}")
    df = pd.read_csv(path, dtype={"code": str, "name": str})
    return [(row["name"], row["code"], row["market"]) for _, row in df.iterrows()]


def _avg_trade_value(price_tables, code, as_of):
    row = price_tables.get(code, {}).get(str(as_of)[:10])
    return float(row.avg_trade_value_20d) if row is not None else 0.0


MOMENTUM_BARS = 20


def _momentum_20d(df_day_slice) -> float:
    """20 日報酬率，給 priority.sort_key="momentum_20d" 當排序鍵。

    ⚠️ 前視：這個函式只認得傳進來的那段序列，呼叫端必須餵**已經切到 as_of**
    的那份（_signal_rows 用的是 evaluate_as_of 回傳的「原始資料」，天生就切
    好了）。見 test_priority_momentum_no_lookahead.py。

    用**訊號序列**（預設還原權息）算，不是未還原價：配息股的除息缺口會讓
    報酬憑空少一截，照那個排序等於系統性地把配息股排到後面。這跟停損價的
    算法同一個選擇——指標與強弱都在還原尺度上，只有成交價與損益用實際價。
    （所以 --signal-price raw 時這個值會含缺口，跟那個模式的其他數字一樣。）

    不夠 MOMENTUM_BARS+1 根 K 棒（上市未滿 20 個交易日的新股）回 0.0 排最後，
    不要用現有根數硬算一個看起來很強的數字去跟老股搶空位。分母 0/NaN 同理
    ——inf/NaN 混進排序鍵的話，排序結果會變成「看起來正常」的垃圾。
    """
    closes = df_day_slice["close"]
    if len(closes) < MOMENTUM_BARS + 1:
        return 0.0
    base = closes.iloc[-(MOMENTUM_BARS + 1)]
    last = closes.iloc[-1]
    if pd.isna(base) or pd.isna(last) or float(base) == 0.0:
        return 0.0
    return float(last) / float(base) - 1.0


def _pct(value, spec: str = ".2%") -> str:
    return "—" if value is None else format(value, spec)


def _print_summary(r: dict) -> None:
    s, g = r["stats"], r["gate"]
    print("=" * 72)
    if r.get("segment"):
        name, start, end = r["segment"]
        print(f"【{name}】{start} ~ {end}　規則檔 {_RULES_PATH.name}")
    print(f"模式 {r['mode']}　停損 {r['stop_scenario']}　滑價 {r['slippage_pct']:.3%}"
          f"　訊號價格 {'還原權息' if r['signal_price'] == 'adjusted' else '未還原'}"
          "（成交損益一律未還原）")
    print(f"股票池 {r['universe']}"
          + ("（核心持股，⚠️ 有存活者偏誤）" if r["universe"] == "core"
             else "（回測起日的流動性前N名，上市，整段不換股）"))
    print(f"持股檔數上限 {r['max_holdings_count']} 檔"
          f"（× 單檔上限 {TRADING_RULES['account_defaults']['max_position_pct']:.0%}"
          f" ＝ 理論最大曝險 {r['max_holdings_count'] * TRADING_RULES['account_defaults']['max_position_pct']:.0%}）")
    if r.get("min_momentum_rank") is not None:
        print(f"相對強度門檻 只買當天動能前 {r['min_momentum_rank']:.0%}"
              "（母體＝整個股票池；2026-12-26課程「挑技術面最強勢的領漲股」）")
    if r.get("trial_exit"):
        print(f"試單出場條件 {'+'.join(r['trial_exit'])}（只套用在試單部位）")
    if r.get("trial_pct") is not None:
        print(f"試單部位上限 淨值的 {r['trial_pct']:.0%}（波段仍照單檔上限）")
    print(f"同日搶空位的排序依據 {r['priority_sort_key']}"
          + ("（20日均成交值，預設）" if r["priority_sort_key"] == "avg_trade_value_20d"
             else "（20日報酬率，強弱排序）"))
    if r["dates"]:
        print(f"標的 {r['codes']} 檔　交易日 {len(r['dates'])} 天"
              f"（{r['dates'][0]} ~ {r['dates'][-1]}）")
    else:
        print("沒有任何交易日落在這個區間")
    print("-" * 72)
    print(f"成交筆數 {len(r['fills'])}　已平倉交易 {s.total_trades} 筆")
    print(f"勝率 {s.win_rate:.1%}　期望值 {s.expectancy:,.0f} 元　"
          f"盈虧比 {s.payoff_ratio if s.payoff_ratio is None else round(s.payoff_ratio, 2)}"
          "（平均獲利÷平均虧損）")
    avg_r = "—" if s.avg_r_multiple is None else f"{s.avg_r_multiple:+.2f}"
    print(f"平均R倍數 {avg_r}（{s.trades_with_r}/{s.total_trades} 筆有停損價）")
    eq_dd = max_drawdown_from_equity(r["equity_curve"])
    if eq_dd.pct is None:
        print("最大回撤（每日淨值）：沒有淨值曲線，算不出來")
    else:
        print(f"最大回撤（每日淨值，含未實現）{eq_dd.amount:,.0f} 元"
              f"＝占峰值 {eq_dd.pct:.2%}（{eq_dd.peak_date} 峰 → {eq_dd.trough_date} 谷）")
    realized_dd = compute_realized_drawdown_pct(s, r["initial_capital"])
    realized_text = f"（占初始資金 {realized_dd:.2%}）" if realized_dd is not None else ""
    print(f"　　　　已實現口徑 {s.max_drawdown:,.0f} 元{realized_text}"
          "——只在平倉那天有點，抱著虧看不到，另列對照用")
    print(f"期末淨值 {r['final_equity']:,.0f} 元"
          f"（帳戶報酬率 {r['final_equity'] / r['initial_capital'] - 1:+.2%}，"
          "分母是初始資金、含閒置現金）")

    cmp = r["comparison"]
    pr, br = cmp["portfolio_return"], cmp["benchmark_return"]
    if pr is None or br is None:
        print("對照0050：資料不足，算不出報酬率對照")
        benchmark_mark = "資料不足"
    else:
        px = cmp["benchmark_return_price_only"]
        px_text = f"（純價格 {px:+.2%}）" if px is not None else ""
        print(f"同期間對照　策略 {pr:+.2%}　vs 0050含息 {br:+.2%}{px_text}"
              f"　（{cmp['window'][0]} ~ {cmp['window'][1]}，同一個視窗）")
        avg_e, max_e = cmp.get("avg_exposure"), cmp.get("max_exposure")
        if avg_e is not None:
            print(f"　　投入比例　平均 {avg_e:.1%}　最高 {max_e:.1%}"
                  "（每日持股市值÷淨值）")
        emr = cmp.get("exposure_matched_return")
        if emr is not None:
            verdict = "選股有加值" if pr > emr else "連照同樣比例丟0050都不如"
            print(f"　　同投入比例的0050 {emr:+.2%}　→ 策略 {pr:+.2%}，{verdict}"
                  "（把「選股能力」與「錢沒投出去」分開）")
        benchmark_mark = "✓" if g.beats_benchmark else "✗"
    print(f"回撤門檻　策略 {_pct(g.max_drawdown_pct)}　vs "
          f"0050含息 {_pct(g.benchmark_drawdown_pct)}（同期、同為每日淨值口徑；"
          + ("門檻＝不超過0050" if g.drawdown_mode == "relative_0050" else
             f"門檻＝固定 {TRADING_RULES['live_trading_gate']['max_drawdown_pct']:.0%}") + "）")
    if g.benchmark_missing_dates:
        print(f"⚠️ 0050 缺 {len(g.benchmark_missing_dates)} 天報價，門檻無法判定："
              + "、".join(str(d) for d in g.benchmark_missing_dates[:10]))
    print(f"放行門檻：{g.status}（筆數{'✓' if g.trade_count_ok else '✗'}　"
          f"回撤{'✓' if g.max_drawdown_ok else '✗'}　贏0050{benchmark_mark}）")
    print("  ⚠️ 0050 用含息報酬，而回測這邊的部位收不到股利（除權息現金還沒接進"
          "引擎）——這個對照刻意對策略不利，打得贏才有意義")
    exits = r.get("exit_reasons") or {}
    if exits:
        print("-" * 72)
        total_exits = sum(exits.values())
        parts = "　".join(f"{k} {v}筆({v / total_exits:.0%})"
                           for k, v in sorted(exits.items(), key=lambda kv: -kv[1]))
        print(f"出場原因：{parts}")
    if r["skipped"]:
        print("-" * 72)
        print("候選被刷掉的原因：", dict(sorted(r["skipped"].items(), key=lambda kv: -kv[1])))
    if r.get("cancelled_orders") or r.get("pending_at_end"):
        print(f"委託沒成交：取消 {r.get('cancelled_orders', 0)} 張（買單漲停順延用完）、"
              f"回測結束時還在等 {r.get('pending_at_end', 0)} 張")
    checked = r["basis_same"] + r["basis_diff"]
    if checked:
        print("-" * 72)
        print(f"價格口徑差異：{r['basis_diff']}/{checked} 組 (檔x日) 的分類不同"
              f"（{r['basis_diff'] / checked:.2%}）——線上用未還原、回測用還原，"
              "這就是回測結論能外推到線上多少的指標")
    if r["data_gaps"]:
        print(f"⚠️ 有 {r['data_gaps']} 個 (檔x日) 的判讀帶著資料不足但書"
              "（分K歷史不夠，該週期沒納入判讀）")
    if r["price_gaps"]:
        print(f"⚠️ 還原後仍有 {len(r['price_gaps'])} 處單日跳空(>=20%)，可能是減資"
              "等本系統還原不掉的事件，那幾天的指標不可信：")
        for code, day, pct in r["price_gaps"][:10]:
            print(f"     {code} {day} {pct:+.1%}")
        if len(r["price_gaps"]) > 10:
            print(f"     ...還有 {len(r['price_gaps']) - 10} 處")
    if r["errors"]:
        print(f"⚠️ 載入失敗 {len(r['errors'])} 檔：{r['errors']}")


def _holdings_axis(raw) -> list:
    """--max-holdings 的值（逗號分隔）→ [int]。不給就回設定檔的預設值。

    0 或負數會讓每一天的每一筆買單都被 holdings_count 擋掉，跑出一張全空的表
    卻「成功」結束——當場炸掉比跑完兩小時才發現好。
    """
    if raw is None:
        return [TRADING_RULES["account_defaults"]["max_holdings_count"]]
    values = []
    for part in str(raw).split(","):
        part = part.strip()
        if not part:
            raise ValueError(f"--max-holdings 有空值：{raw!r}")
        try:
            n = int(part)
        except ValueError as exc:
            raise ValueError(f"--max-holdings 只接受整數，收到 {part!r}") from exc
        if n < 1:
            raise ValueError(f"--max-holdings 必須 >= 1，收到 {n}")
        values.append(n)
    return values


def _segments(args) -> list:
    """--train/--test → [(區段名, 起日, 迄日)]，都沒給就是 []。"""
    out = []
    for name, flag, raw in (("調參段", "--train", args.train), ("驗證段", "--test", args.test)):
        if raw is None:
            continue
        parts = raw.split(":")
        try:
            ok = len(parts) == 2 and all(
                date.fromisoformat(p).isoformat() == p for p in parts) and parts[0] <= parts[1]
        except ValueError:
            ok = False
        if not ok:
            raise ValueError(f"{flag} 的格式是 起日:迄日（YYYY-MM-DD:YYYY-MM-DD），收到 {raw!r}")
        out.append((name, parts[0], parts[1]))
    if out and (args.start or args.end):
        raise ValueError("--train/--test 不可跟 --start/--end 併用")
    if len(out) == 2 and out[0][2] >= out[1][1]:
        raise ValueError("驗證段必須在調參段結束之後才開始，兩段不可重疊")
    return out


def _segment_table(results) -> str:
    """分段結果的 markdown 對照表，每個（區段×情境）一列。"""
    lines = ["| 區段 | 停損 | 滑價 | 報酬 | 0050含息報酬 | 最大回撤 | 0050最大回撤 | 平均R | 勝率 "
             "| 已平倉 | 平均投入比例 | 放行門檻 |", "|" + "---|" * 12]
    for r in results:
        s, g, c = r["stats"], r["gate"], r["comparison"]
        lines.append("| " + " | ".join([
            r["segment"][0], str(r["stop_scenario"]), f"{r['slippage_pct']:.1%}",
            _pct(c["portfolio_return"], "+.2%"), _pct(c["benchmark_return"], "+.2%"),
            _pct(g.max_drawdown_pct), _pct(g.benchmark_drawdown_pct),
            "—" if s.avg_r_multiple is None else f"{s.avg_r_multiple:+.2f}",
            f"{s.win_rate:.1%}", str(s.total_trades),
            _pct(c["avg_exposure"], ".1%"), g.status]) + " |")
    return "\n".join(lines)


def _trial_exit_keys(raw) -> tuple:
    """--trial-exit 的值 → 要套用的條件鍵（依 TRIAL_EXIT_KEYS 的順序）。"""
    if raw is None:
        return ()
    if raw == "all":
        return TRIAL_EXIT_KEYS
    parts = raw.split(",")
    unknown = [p for p in parts if p not in TRIAL_EXIT_KEYS]
    if unknown:
        raise ValueError(f"--trial-exit 只接受 all 或 {TRIAL_EXIT_KEYS}，收到 {raw!r}")
    return tuple(k for k in TRIAL_EXIT_KEYS if k in parts)


def _trial_pct(enabled: bool):
    """--trial-sizing 的值 → 試單部位上限。數字的單一來源是 sop_rules.yaml。"""
    return RULES["entry_rules"]["sizing"]["trial_pct"]["value"] if enabled else None


def _output_tag(r: dict) -> str:
    """輸出檔名的區辨字串。**每一條情境軸都要在裡面**——少一條，那一軸的不同組
    就會互相蓋掉（2026-12-26 加了 --priority-sort-key 之後，momentum 那趟就把
    對照組的逐筆 CSV 蓋掉了，見 test_backtest_scenario_axes.py 的模組 docstring）。
    """
    return (f"{r['mode']}_{r['universe']}_{r['stop_scenario']}"
            f"_slip{r['slippage_pct']}_{r['signal_price']}"
            f"_{r['priority_sort_key']}_hold{r['max_holdings_count']}"
            + ("" if r.get("min_momentum_rank") is None
               else f"_mom{r['min_momentum_rank']}")
            + (f"_trialexit-{'-'.join(r['trial_exit'])}" if r.get("trial_exit") else "")
            + ("" if r.get("trial_pct") is None else f"_trialpct{r['trial_pct']}")
            + ("_{}_{}_{}".format(*r["segment"]) if r.get("segment") else ""))


def _write_outputs(r: dict) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = _output_tag(r)
    if r["fills"]:
        pd.DataFrame([vars(f) for f in r["fills"]]).to_csv(
            OUTPUT_DIR / f"fills_{tag}.csv", index=False, encoding="utf-8")
    if r["closed"]:
        pd.DataFrame([vars(t) for t in r["closed"]]).to_csv(
            OUTPUT_DIR / f"closed_trades_{tag}.csv", index=False, encoding="utf-8")
    pd.DataFrame(r["equity_curve"], columns=["date", "equity"]).to_csv(
        OUTPUT_DIR / f"equity_{tag}.csv", index=False, encoding="utf-8")


def _scenario_results(args, token: str, start: str, end: str, segment: tuple = None):
    """跑完 args 指定的每一組情境，逐組 yield。"""
    if args.stop_scenario == "all":
        stop_scenarios = [sc for sc in STOP_SCENARIOS if sc is not None]
    elif args.stop_scenario == "default":
        stop_scenarios = [None]
    else:
        stop_scenarios = [args.stop_scenario]
    slippages = [float(x) for x in args.slippage.split(",")]
    holdings_axis = _holdings_axis(args.max_holdings)
    trial_exit = _trial_exit_keys(args.trial_exit)

    # 判讀只算一次，所有情境共用（見 prepare_context 的 docstring）
    ctx = prepare_context(args.mode, token, start, end,
                           signal_price=args.signal_price,
                           measure_basis_diff=args.measure_price_basis_diff,
                           universe=args.universe, universe_top_n=args.universe_top_n,
                           trial_exit=bool(trial_exit),
                           universe_as_of=DEFAULT_START if segment else None)
    if segment and ctx["errors"]:
        # 少幾檔就是換了股票池，兩段會對不起來
        raise RuntimeError(f"{segment[0]}有 {len(ctx['errors'])} 檔載入失敗，不出結論："
                           f"{ctx['errors']}")

    for stop in stop_scenarios:
        for slip in slippages:
            for holdings in holdings_axis:
                result = run(args.mode, token, start, end,
                              stop if stop else None, slip, args.initial_capital,
                              signal_price=args.signal_price,
                              measure_basis_diff=args.measure_price_basis_diff,
                              universe=args.universe,
                              universe_top_n=args.universe_top_n, ctx=ctx,
                              priority_sort_key=args.priority_sort_key,
                              max_holdings_count=holdings,
                              min_momentum_rank=args.min_momentum_rank,
                              trial_exit=trial_exit,
                              trial_pct=_trial_pct(args.trial_sizing))
                result["stop_scenario"] = stop or "default"
                result["segment"] = segment
                yield result


def run_segments(args, segments: list, token: str, on_result=lambda r: None) -> list:
    """每段各自載入資料、各自以初始資金空手開始。資料只抓到該段迄日，
    調參段從源頭就拿不到驗證段的資料（起日之前則多抓暖身）。"""
    results = []
    for segment in segments:
        for result in _scenario_results(args, token, segment[1], segment[2], segment):
            on_result(result)
            results.append(result)
    return results


def _report(result: dict) -> None:
    _print_summary(result)
    _write_outputs(result)
    print(flush=True)


if __name__ == "__main__":
    args = _parse_args()
    token = args.token or os.environ.get("FINMIND_TOKEN", "")

    if args.rebuild_universe_snapshot:
        snapshot = _build_liquidity_snapshot(args.start or DEFAULT_START,
                                              args.universe_top_n)
        print(f"股票池快照已寫入 {snapshot}（請一併進版控，重跑才會用同一份）")
        # 建快照是維護動作，不順便跑回測——換股票池就是換一個實驗，要另外
        # 明確地下一次回測指令，不要讓它混在同一次執行裡發生。
        raise SystemExit(0)

    segments = _segments(args)
    if segments:
        print(_segment_table(run_segments(args, segments, token, on_result=_report)))
    else:
        for result in _scenario_results(args, token, args.start, args.end):
            _report(result)

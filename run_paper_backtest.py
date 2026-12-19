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

已知限制（會寫進報告，不要事後才發現）：
  - 訊號與成交都用**未還原**價（券商App口徑）。還原權息接線是下一步
    （backtest/data_fetch.fetch_adjusted_daily 已經備好）。
  - 不處理除權息：回測期間有配息的個股，價格序列會有向下缺口，指標與
    損益都沒有還原。
  - 賣出減碼＝全部出場、不模擬當沖（見 paper_engine 模組 docstring）。
  - 現金當天回補：盤後定價成交當天就把賣出價款算回現金，沒有模擬 T+2
    交割。對「同一天賣掉A再買B」的情形會比實際寬鬆。
  - 只對現在的觀察清單回測，有存活者偏誤（跟 historical_backtest.py 同一個
    性質，見該檔 docstring）。

用法：
    python3 run_paper_backtest.py --mode full_mtf
    python3 run_paper_backtest.py --mode long_only --start 2024-01-01 --stop-scenario all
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
    check_live_trading_gate,
    compute_max_drawdown_pct,
    compute_positions,
    compute_stats,
    match_fifo,
)
from performance import TRADING_RULES
from sop_decision import RULES, classify_final
from stock_core import STOCK_NAME_MAP, unique_watchlist

OUTPUT_DIR = Path(__file__).parent / "backtest" / "output" / "paper_backtest"

# 指標暖身：日線 MA240 要 240 個交易日，多抓一段緩衝確保回測窗口第一天就有
# 完整的指標歷史（沿用 historical_backtest.WARMUP_CALENDAR_DAYS 的理由與值）。
WARMUP_CALENDAR_DAYS = 420

# full_mtf 的分K來自封存檔，比日線短很多。預設起點留空＝由資料自己決定
# （哪一天開始四週期都齊備，就從那天開始），不要寫死一個會過期的日期。
MODES = ("long_only", "full_mtf")


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=MODES, default="full_mtf")
    p.add_argument("--start", default=None, help="回測起日（預設：資料允許的最早一天）")
    p.add_argument("--end", default=None, help="回測迄日（預設：資料最後一天）")
    p.add_argument("--stop-scenario", default="default",
                    help="default / all / MA5 / MA35 / MA120")
    p.add_argument("--slippage", default="0",
                    help="滑價pct，逗號分隔可跑多組，例如 0,0.001,0.003")
    p.add_argument("--initial-capital", type=float, default=1_000_000.0)
    p.add_argument("--token", default=None, help="FinMind token（預設讀 FINMIND_TOKEN）")
    return p.parse_args()


def _load_all_frames(watchlist, api_token, fetch_start, end_date, use_intraday):
    """每檔抓一次、算一次指標。之後所有 as_of 都只是對這份資料切片
    （見 multi_timeframe_check.evaluate_as_of 的 docstring）。"""
    loaded, errors = {}, {}

    def _one(name, code, market):
        try:
            # as_of_date 帶回測迄日：載入端就不會抓到回測範圍之外的資料，
            # 而且 full_mtf 會走封存檔路徑（不打 Fugle）。
            frames, overrides = load_frames(code, market, api_token, "",
                                             fetch_start, as_of_date=end_date)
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


def _trading_dates(loaded, start, end):
    """所有個股日線交易日的聯集（排序）。用聯集不是交集：某檔停牌/剛上市
    不該讓整個回測少掉那一天。"""
    days = set()
    for info in loaded.values():
        col = info["frames"]["日"]["date"].astype(str).str[:10]
        days.update(col.tolist())
    days = sorted(d for d in days if (not start or d >= start) and (not end or d <= end))
    return days


def _price_lookup_from(loaded):
    """(code, date) -> {open, close, prev_close}，一律用未還原（實際）價。
    順便把 20 日均成交值算好——那是 trading_rules.yaml 的 priority.sort_key
    指定的排序依據（同日訊號數超過現金/空位時誰優先），直接用日線的
    close x volume 滾動平均，不要拿收盤價之類的代理值湊。"""
    tables = {}
    for code, info in loaded.items():
        df = info["frames"]["日"]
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


def run(mode: str, api_token: str, start: str, end: str, stop_scenario, slippage_pct: float,
        initial_capital: float) -> dict:
    watchlist = [(n, c, m) for n, c, m in unique_watchlist(STOCK_NAME_MAP) if m == "TW"]
    fetch_start = None
    if start:
        fetch_start = (date.fromisoformat(start) - timedelta(days=WARMUP_CALENDAR_DAYS)).isoformat()
    fetch_start = fetch_start or "2023-01-01"

    loaded, errors = _load_all_frames(watchlist, api_token, fetch_start, end,
                                       use_intraday=(mode == "full_mtf"))
    if not loaded:
        raise RuntimeError(f"沒有任何一檔載入成功：{errors}")

    dates = _trading_dates(loaded, start, end)
    price_lookup, price_tables = _price_lookup_from(loaded)

    account = Account(account_id=f"bt_{mode}", label=f"回測({mode})",
                       initial_capital=initial_capital)
    costs = {**COSTS, "slippage": {**COSTS.get("slippage", {}), "pct": slippage_pct}}

    cash = initial_capital
    all_fills: list = []
    equity_curve = []
    skipped_counts: dict = {}
    data_gaps = 0

    for as_of in dates:
        positions = compute_positions(all_fills)
        held_value = 0.0
        for p in positions:
            px = price_lookup(p.code, as_of)
            held_value += (px["close"] if px else p.avg_cost) * p.shares
        equity = cash + held_value

        signals = []
        for code, info in loaded.items():
            try:
                result = evaluate_as_of(info["frames"], as_of, "TW", info["overrides"],
                                         include_dataframes=True)
            except ValueError:
                continue  # 這檔在這個 as_of 還沒有任何日K（例如晚上市）
            if str(result["資料日期"])[:10] != as_of:
                continue  # 這檔當天沒交易（停牌/還沒上市），不是新的判讀
            if result["資料不足但書"]:
                data_gaps += 1
            signals.append(pe.SignalRow(
                code=code, name=info["name"],
                signal=classify_final(result["最終建議"]),
                close=float(result["收盤"]),
                stop_loss=pe.stop_loss_price(result["原始資料"]["日"], stop_scenario),
                avg_trade_value_20d=_avg_trade_value(price_tables, code, as_of),
                entry_reason_detail=result["最終建議"],
            ))

        plan = pe.plan_orders(date.fromisoformat(as_of), account, equity, cash,
                               positions, signals,
                               universe_version=_universe_version(mode))
        for s in plan.skipped:
            key = s["binding_constraint"]
            skipped_counts[key] = skipped_counts.get(key, 0) + 1

        fills = pe.execute_orders(plan.orders, [date.fromisoformat(d) for d in dates],
                                   price_lookup, costs=costs)
        for f in fills:
            gross = f.price * f.shares
            cash += (-gross - f.fee) if f.side == "買" else (gross - f.fee - f.tax)
        all_fills.extend(fills)
        equity_curve.append((as_of, equity))

    closed = match_fifo(all_fills)
    stats = compute_stats(closed)
    final_equity = equity_curve[-1][1] if equity_curve else initial_capital
    gate = check_live_trading_gate(stats, initial_capital,
                                   portfolio_return=(final_equity / initial_capital - 1),
                                   benchmark_return=None)
    return {
        "mode": mode, "stop_scenario": stop_scenario, "slippage_pct": slippage_pct,
        "initial_capital": initial_capital,
        "dates": dates, "fills": all_fills, "closed": closed, "stats": stats,
        "gate": gate, "equity_curve": equity_curve, "final_equity": final_equity,
        "skipped": skipped_counts, "errors": errors, "data_gaps": data_gaps,
        "codes": len(loaded),
    }


def _universe_version(mode: str) -> str:
    """每筆 Order/Fill 都會記這個字串（見 ledger_store.Order.universe_version），
    之後才分得出某筆成交是哪一版股票池/哪個模式跑出來的。"""
    tag = TRADING_RULES["stock_pool"]["version_tag"]
    return f"{tag}|backtest:{mode}"


def _avg_trade_value(price_tables, code, as_of):
    row = price_tables.get(code, {}).get(str(as_of)[:10])
    return float(row.avg_trade_value_20d) if row is not None else 0.0


def _print_summary(r: dict) -> None:
    s, g = r["stats"], r["gate"]
    print("=" * 72)
    print(f"模式 {r['mode']}　停損 {r['stop_scenario']}　滑價 {r['slippage_pct']:.3%}")
    if r["dates"]:
        print(f"標的 {r['codes']} 檔　交易日 {len(r['dates'])} 天"
              f"（{r['dates'][0]} ~ {r['dates'][-1]}）")
    else:
        print("沒有任何交易日落在這個區間")
    print("-" * 72)
    print(f"成交筆數 {len(r['fills'])}　已平倉交易 {s.total_trades} 筆")
    print(f"勝率 {s.win_rate:.1%}　期望值 {s.expectancy:,.0f} 元　"
          f"獲利因子 {s.profit_factor if s.profit_factor is None else round(s.profit_factor, 2)}")
    print(f"平均R倍數 {s.avg_r_multiple}（{s.trades_with_r}/{s.total_trades} 筆有停損價）")
    dd = compute_max_drawdown_pct(s, r["initial_capital"])
    dd_text = f"（占初始資金 {dd:.2%}）" if dd is not None else ""
    print(f"最大回撤 {s.max_drawdown:,.0f} 元{dd_text}")
    print(f"期末淨值 {r['final_equity']:,.0f} 元")
    print(f"放行門檻：{g.status}（筆數{'✓' if g.trade_count_ok else '✗'}　"
          f"回撤{'✓' if g.max_drawdown_ok else '✗'}　對照0050：未串接）")
    if r["skipped"]:
        print("-" * 72)
        print("候選被刷掉的原因：", dict(sorted(r["skipped"].items(), key=lambda kv: -kv[1])))
    if r["data_gaps"]:
        print(f"⚠️ 有 {r['data_gaps']} 個 (檔x日) 的判讀帶著資料不足但書"
              "（分K歷史不夠，該週期沒納入判讀）")
    if r["errors"]:
        print(f"⚠️ 載入失敗 {len(r['errors'])} 檔：{r['errors']}")


def _write_outputs(r: dict) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{r['mode']}_{r['stop_scenario']}_slip{r['slippage_pct']}"
    if r["fills"]:
        pd.DataFrame([vars(f) for f in r["fills"]]).to_csv(
            OUTPUT_DIR / f"fills_{tag}.csv", index=False, encoding="utf-8")
    if r["closed"]:
        pd.DataFrame([vars(t) for t in r["closed"]]).to_csv(
            OUTPUT_DIR / f"closed_trades_{tag}.csv", index=False, encoding="utf-8")
    pd.DataFrame(r["equity_curve"], columns=["date", "equity"]).to_csv(
        OUTPUT_DIR / f"equity_{tag}.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    args = _parse_args()
    token = args.token or os.environ.get("FINMIND_TOKEN", "")

    scenarios = RULES["entry_rules"]["trial"]["failure_exit"]["stop_loss_ma"]["日"]["scenarios"]
    if args.stop_scenario == "all":
        stop_scenarios = list(scenarios)
    elif args.stop_scenario == "default":
        stop_scenarios = [None]
    else:
        stop_scenarios = [args.stop_scenario]
    slippages = [float(x) for x in args.slippage.split(",")]

    for stop in stop_scenarios:
        for slip in slippages:
            result = run(args.mode, token, args.start, args.end,
                          stop if stop else None, slip, args.initial_capital)
            result["stop_scenario"] = stop or "default"
            _print_summary(result)
            _write_outputs(result)
            print()

"""
資料存取層：日線價格（未還原／還原權息）＋流動性排行名單。

- 未還原（接近券商App口徑）：直接沿用 stock_core.get_stock_data()（FinMind
  TaiwanStockPrice），跟主站判讀用的是同一份資料來源/口徑。
- 還原權息：FinMind 的 TaiwanStockPriceAdj（官方還原股價表）官網文件註明
  「只限 Backer/Sponsor 付費方案」，免費額度/一般token呼叫會失敗
  （實測回400：'Your level is free...'）。改用免費可查的
  TaiwanStockDividendResult（除權除息結果表，TWSE/TPEx官方公告的
  before_price/after_price）自行往前還原：對每一次除權息事件，
  ex_date當天及之後的收盤價維持原值，ex_date以前的價格全部乘上
  ratio=after_price/before_price（多次事件連乘），數學上等同標準的
  「以目前股價為基準」還原法。
  TaiwanStockDividendResult只涵蓋除權除息，另外兩種會造成價格斷層的事件
  各有自己的免費資料集，一併還原（2026-12-25 補）：
    分割／面額變更  TaiwanStockSplitPrice（fetch_split_events）
    減資　　　　　　TaiwanStockCapitalReductionReferencePrice
                    （fetch_capital_reduction_events，ratio>1）
  三種事件都轉成同一個[date, ratio]形狀餵進還原函式。還原不掉的殘餘斷層
  （三個資料集都沒涵蓋的事件）仍由detect_price_gaps()抓出來寫進報告。
- 流動性前100名：FinMind免費額度查不到「不指定data_id」的全市場批次資料
  （實測回400 'Your level is free'），改用本專案institutional_ranking.py
  同款的作法——直接打TWSE／TPEx官方公開API拿全市場當天量值（免金鑰）。

本模組對外部API呼叫一律落地快取成本機CSV（backtest/cache/），重跑分析
不用重打API；快取不進版控（.gitignore: backtest/cache/）。
"""

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests

from stock_core import fetch_finmind, get_stock_data

CACHE_DIR = Path(__file__).parent / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

TWSE_MI_INDEX_URL = "https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX"
TPEX_OTC_QUOTES_URL = "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes"


# ------------------------------------------------------------------
# 未還原日線（券商App口徑，供指標校驗、以及「校驗用」收盤比對）
# ------------------------------------------------------------------
def fetch_raw_daily(code: str, market: str, start_date: str, end_date: str,
                     api_token: str = "") -> pd.DataFrame:
    cache_file = CACHE_DIR / f"raw_{code}_{start_date}_{end_date}.csv"
    if cache_file.exists():
        df = pd.read_csv(cache_file, dtype={"stock_id": str})
    else:
        df = get_stock_data(code, market, start_date, end_date, api_token)
        df.to_csv(cache_file, index=False)
    # FinMind偶爾會出現整列open/max/min/close/volume全是0的壞資料（實測
    # 2317/3491/5347/2449/3665/7792/8042都各有1~2天，比對券商/交易所都是
    # 正常交易日，判斷是資料源那邊的單日異常，不是真的零股價）。這種壞列
    # 會污染MA/EMA/KD等所有指標計算，一律先剔除。
    if "close" in df.columns and not df.empty:
        bad = df["close"] <= 0
        if bad.any():
            df = df[~bad].reset_index(drop=True)
    return df


# ------------------------------------------------------------------
# 除權除息事件（還原用）
# ------------------------------------------------------------------
def fetch_dividend_events(code: str, start_date: str, end_date: str,
                           api_token: str = "") -> pd.DataFrame:
    """回傳 [date, ratio]，ratio = after_price/before_price（<1）。
    date 往前（不含當天）的價格都要乘上這個ratio。"""
    cache_file = CACHE_DIR / f"div_{code}_{start_date}_{end_date}.csv"
    if cache_file.exists():
        df = pd.read_csv(cache_file)
    else:
        raw = fetch_finmind("TaiwanStockDividendResult", code, start_date, end_date, api_token)
        if raw.empty:
            df = pd.DataFrame(columns=["date", "ratio"])
        else:
            df = pd.DataFrame({
                "date": raw["date"],
                "ratio": raw["after_price"] / raw["before_price"],
            })
        df.to_csv(cache_file, index=False)
    return df


def _ratio_events(raw: pd.DataFrame, before_col: str, after_col: str) -> pd.DataFrame:
    """把 FinMind 的「事件前價格／事件後參考價」兩欄換成還原用的
    [date, ratio]，跟 fetch_dividend_events() 同一個形狀，三種事件才能餵進
    同一個還原函式。"""
    if raw.empty:
        return pd.DataFrame(columns=["date", "ratio"])
    return pd.DataFrame({
        "date": raw["date"],
        "ratio": raw[after_col] / raw[before_col],
    })


def _concat_events(frames: List[pd.DataFrame]) -> pd.DataFrame:
    """合併多組 [date, ratio]。空表要先濾掉——pandas 對「含空表的 concat」
    發 FutureWarning，而且未來版本會改變結果的 dtype 判定方式（事件表常常
    是空的：多數個股沒有分割也沒有減資）。"""
    non_empty = [f for f in frames if not f.empty]
    if not non_empty:
        return pd.DataFrame(columns=["date", "ratio"])
    return pd.concat(non_empty, ignore_index=True)


def fetch_split_events(code: str, start_date: str, end_date: str,
                        api_token: str = "") -> pd.DataFrame:
    """股票分割／面額變更（TaiwanStockSplitPrice，免費額度查得到）。
    回傳 [date, ratio]，ratio = after_price/before_price（<1，例如 1:4 分割
    是 0.25）。date 往前（不含當天）的價格都要乘上這個 ratio。

    這是 0050 2025-06-18 那次 1:4 分割（188.65 → 47.16）唯一的資料來源——
    TaiwanStockDividendResult 不涵蓋分割。"""
    cache_file = CACHE_DIR / f"split_{code}_{start_date}_{end_date}.csv"
    if cache_file.exists():
        return pd.read_csv(cache_file)
    raw = fetch_finmind("TaiwanStockSplitPrice", code, start_date, end_date, api_token)
    df = _ratio_events(raw, "before_price", "after_price")
    # 寫檔放在 fetch_finmind 之後：API 失敗時例外往上拋、不留下空快取檔。
    # 留下來的話下次重跑會把「查不到（例如 402 額度用完）」讀成「沒有分割」。
    df.to_csv(cache_file, index=False)
    return df


def fetch_capital_reduction_events(code: str, start_date: str, end_date: str,
                                    api_token: str = "") -> pd.DataFrame:
    """減資（TaiwanStockCapitalReductionReferencePrice，免費額度查得到）。
    回傳 [date, ratio]，ratio = PostReductionReferencePrice /
    ClosingPriceonTheLastTradingDay。減資股數變少、參考價往上，所以
    **ratio > 1**（除權息與分割都 < 1），往前還原是把事件日之前的價格乘大。

    限制（寫進報告、不自己編數字）：現金減資會退還現金給股東，而參考價公式
    已經把「退現」與「減資比例」綁在一起算進 after/before 裡。這裡只當成
    價格連續性處理，等於沒把那筆退現算成報酬——對有現金減資的個股，含息
    報酬會**低估**一點點，跟「回測部位收不到股利」同一個性質。"""
    cache_file = CACHE_DIR / f"reduction_{code}_{start_date}_{end_date}.csv"
    if cache_file.exists():
        return pd.read_csv(cache_file)
    raw = fetch_finmind("TaiwanStockCapitalReductionReferencePrice", code,
                         start_date, end_date, api_token)
    df = _ratio_events(raw, "ClosingPriceonTheLastTradingDay",
                        "PostReductionReferencePrice")
    df.to_csv(cache_file, index=False)
    return df


def fetch_continuity_events(code: str, start_date: str, end_date: str,
                             api_token: str = "") -> pd.DataFrame:
    """分割＋減資合起來的 [date, ratio]。這兩種是**單位換算**、不是報酬，
    所以兩條序列（還原價與含息）都只往前乘 ratio——名字叫 continuity 就是
    為了跟除權息（含息序列要往後補回來）分開，避免把 1:4 分割當成 +300%
    報酬（見 apply_total_return_adjustment 的 continuity_events 參數）。"""
    frames = [
        fetch_split_events(code, start_date, end_date, api_token),
        fetch_capital_reduction_events(code, start_date, end_date, api_token),
    ]
    return _concat_events(frames)


def apply_back_adjustment(df_raw: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """對 open/max/min/close 做「向前還原」：事件日之前（不含當天）的價格
    全部乘上事件 ratio，多個事件連乘。不改 volume（還原股價不等比例還原
    成交量，股數型還原超出本次需求）。"""
    df = df_raw.copy()
    if df.empty:
        return df
    dates = pd.to_datetime(df["date"])
    factor = pd.Series(1.0, index=df.index)
    for _, ev in events.iterrows():
        ev_date = pd.Timestamp(ev["date"])
        mask = dates < ev_date
        factor.loc[mask] *= ev["ratio"]
    for col in ("open", "max", "min", "close"):
        if col in df.columns:
            df[col] = df[col] * factor
    df["adj_factor"] = factor
    return df


def fetch_adjusted_daily(code: str, market: str, start_date: str, end_date: str,
                          api_token: str = "") -> pd.DataFrame:
    """market!="TW" (指數/美股) 沒有除權息事件，直接回傳未還原資料。"""
    df_raw = fetch_raw_daily(code, market, start_date, end_date, api_token)
    if df_raw.empty or market != "TW":
        return df_raw
    events = _concat_events([
        fetch_dividend_events(code, start_date, end_date, api_token),
        fetch_continuity_events(code, start_date, end_date, api_token),
    ])
    return apply_back_adjustment(df_raw, events)


def fetch_continuity_adjusted_daily(code: str, market: str, start_date: str, end_date: str,
                                     api_token: str = "") -> pd.DataFrame:
    """「純價格」對照序列：只做分割/減資的單位換算，**不**把股利加回去。

    用途是報告裡「同期0050含息 +258%（純價格 X%）」的那個 X——讓人看出這段
    報酬有多少是配息貢獻的，所以刻意不含息。但它一樣會跨過分割：不換算的話
    0050 這欄會是 -19.41%、印在 +258% 旁邊，正好是舊報告警告過的
    「照字面看就會錯」。換算後約 +222%，跟含息的 +258% 一起看才有意義。

    （跟 fetch_adjusted_daily 的差別只有「不吃除權息事件」；跟
    fetch_raw_daily 的差別是「做了分割/減資換算」。成交與損益一律用
    fetch_raw_daily 的未還原價，不是這一份。）"""
    df_raw = fetch_raw_daily(code, market, start_date, end_date, api_token)
    if df_raw.empty or market != "TW":
        return df_raw
    return apply_back_adjustment(
        df_raw, fetch_continuity_events(code, start_date, end_date, api_token))


def apply_total_return_adjustment(df_raw: pd.DataFrame, events: pd.DataFrame,
                                   continuity_events: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """跟apply_back_adjustment()用同一組除權息比例資料(ratio=after_price/
    before_price)，但方向相反：不是把「事件日之前」的價格往下乘ratio還原，
    是把「事件日(含)之後」的價格往上乘1/ratio，模擬股利有重新投入、不會
    因為除權息而讓價格序列出現向下的缺口。多個事件連乘，用於跟0050這類
    ETF對照時的「含息報酬率」計算（見fetch_total_return_daily），不用於
    個股本身的訊號判斷（訊號判斷要用apply_back_adjustment()的還原股價）。

    continuity_events（分割／減資，見fetch_continuity_events）走的是**另一個
    方向**：跟apply_back_adjustment()一樣往前乘ratio，不往後乘1/ratio。
    分割不是報酬、是單位換算——1:4分割往後乘1/0.25會讓含息序列憑空生出
    +300%報酬，比「漏掉分割所以低估75%」那個bug更糟。不傳就是None，行為
    跟加這個參數之前完全相同。"""
    df = df_raw.copy()
    if df.empty:
        return df
    dates = pd.to_datetime(df["date"])
    factor = pd.Series(1.0, index=df.index)
    for _, ev in events.iterrows():
        ev_date = pd.Timestamp(ev["date"])
        mask = dates >= ev_date
        factor.loc[mask] *= 1.0 / ev["ratio"]
    if continuity_events is not None:
        for _, ev in continuity_events.iterrows():
            ev_date = pd.Timestamp(ev["date"])
            mask = dates < ev_date
            factor.loc[mask] *= ev["ratio"]
    for col in ("open", "max", "min", "close"):
        if col in df.columns:
            df[col] = df[col] * factor
    df["total_return_factor"] = factor
    return df


def fetch_total_return_daily(code: str, market: str, start_date: str, end_date: str,
                              api_token: str = "") -> pd.DataFrame:
    """含息（總報酬）日線：只用於跟0050等ETF對照績效時的報酬率計算，不是
    個股訊號判斷用的還原股價（那是fetch_adjusted_daily()）。
    market!="TW"時沒有除權息事件，直接回傳未還原資料。"""
    df_raw = fetch_raw_daily(code, market, start_date, end_date, api_token)
    if df_raw.empty or market != "TW":
        return df_raw
    events = fetch_dividend_events(code, start_date, end_date, api_token)
    continuity = fetch_continuity_events(code, start_date, end_date, api_token)
    return apply_total_return_adjustment(df_raw, events, continuity_events=continuity)


def detect_price_gaps(df_adj: pd.DataFrame, threshold: float = 0.20) -> pd.DataFrame:
    """粗略抓「還原後仍有單日跳空」的日子（例如減資造成、但
    TaiwanStockDividendResult沒有涵蓋的價格斷層），回傳供報告列限制用，
    不影響回測本身的訊號判斷。"""
    df = df_adj.copy()
    pct = df["close"].pct_change()
    flagged = df.loc[pct.abs() >= threshold, ["date", "close"]].copy()
    flagged["pct_change"] = pct[pct.abs() >= threshold]
    return flagged


# ------------------------------------------------------------------
# 流動性排行名單：TWSE（上市，近5個交易日成交金額均值）＋
# TPEx（上櫃，官方API只回傳最新一個交易日，無歷史查詢參數）
# ------------------------------------------------------------------
def _is_ordinary_stock_code(code: str) -> bool:
    """只留一般個股（4碼純數字、非00開頭的ETF/ETN、非含字母的特別股）。"""
    return code.isdigit() and len(code) == 4 and not code.startswith("00")


def fetch_twse_daily_turnover(trade_date: str) -> Dict[str, Tuple[float, str]]:
    """trade_date: 'YYYYMMDD'。回傳 {code: (成交金額, 證券名稱)}，非交易日回傳空dict。"""
    cache_file = CACHE_DIR / f"twse_turnover_{trade_date}.csv"
    if cache_file.exists():
        cached = pd.read_csv(cache_file, dtype={"code": str, "name": str})
        return {c: (t, n) for c, t, n in zip(cached["code"], cached["turnover"], cached["name"])}

    try:
        resp = requests.get(TWSE_MI_INDEX_URL,
                             params={"response": "json", "date": trade_date, "type": "ALLBUT0999"},
                             timeout=40)
        payload = resp.json()
    except Exception:
        return {}
    if payload.get("stat") != "OK":
        return {}

    result = {}
    for table in payload.get("tables", []):
        fields = table.get("fields") or []
        if "證券代號" in fields and "成交金額" in fields:
            idx_code = fields.index("證券代號")
            idx_name = fields.index("證券名稱")
            idx_amt = fields.index("成交金額")
            for row in table.get("data", []):
                code = row[idx_code]
                if not _is_ordinary_stock_code(code):
                    continue
                try:
                    result[code] = (float(row[idx_amt].replace(",", "")), row[idx_name])
                except (ValueError, AttributeError):
                    continue
            break

    pd.DataFrame([{"code": c, "turnover": t, "name": n} for c, (t, n) in result.items()]) \
        .to_csv(cache_file, index=False)
    return result


def fetch_tpex_latest_turnover() -> Dict[str, Tuple[float, str]]:
    """上櫃：官方open API只提供「最新一個交易日」快照，沒有歷史日期參數
    （跟institutional_ranking.py註記的限制一樣），只能抓到呼叫當下那一天。
    回傳 {code: (成交金額, 證券名稱)}。"""
    cache_file = CACHE_DIR / "tpex_turnover_latest.csv"
    if cache_file.exists():
        cached = pd.read_csv(cache_file, dtype={"code": str, "name": str})
        return {c: (t, n) for c, t, n in zip(cached["code"], cached["turnover"], cached["name"])}

    try:
        resp = requests.get(TPEX_OTC_QUOTES_URL, timeout=40)
        data = resp.json()
    except Exception:
        return {}

    result = {}
    for row in data:
        code = row.get("SecuritiesCompanyCode", "")
        if not _is_ordinary_stock_code(code):
            continue
        try:
            result[code] = (float(row.get("TransactionAmount", "0").replace(",", "")),
                             row.get("CompanyName", ""))
        except (ValueError, AttributeError):
            continue

    pd.DataFrame([{"code": c, "turnover": t, "name": n} for c, (t, n) in result.items()]) \
        .to_csv(cache_file, index=False)
    return result


def _recent_trading_dates(n: int, as_of: Optional[str] = None) -> List[str]:
    """往回找最近n個「可能是交易日」的西曆日期（週一~週五），實際是否真的
    有成交由fetch_twse_daily_turnover()依stat=='OK'過濾。多抓一些緩衝
    （國定假日）。回傳'YYYYMMDD'字串，新到舊。"""
    from datetime import date as date_cls
    from datetime import timedelta
    end = date_cls.fromisoformat(as_of) if as_of else date_cls.today()
    out = []
    d = end
    while len(out) < n + 5 and (end - d).days < 30:
        if d.weekday() < 5:
            out.append(d.strftime("%Y%m%d"))
        d -= timedelta(days=1)
    return out


def twse_avg_turnover(lookback_days: int = 5, as_of: Optional[str] = None
                       ) -> Tuple[pd.Series, Dict[str, str], List[str]]:
    """上市股票近lookback_days個交易日的成交金額均值。
    回傳 (均值Series, {code: 名稱}, 真正用到的交易日清單'YYYYMMDD')。

    第三個回傳值是給股票池快照記錄用的——「這份名單是用哪幾天的成交值算
    出來的」要留下來，才驗得出它沒有用到回測起日之後的資料（見
    run_paper_backtest 的 liquidity 快照）。"""
    turnover_sums: Dict[str, float] = {}
    turnover_counts: Dict[str, int] = {}
    names: Dict[str, str] = {}
    used_dates: List[str] = []
    for d in _recent_trading_dates(lookback_days, as_of):
        day_data = fetch_twse_daily_turnover(d)
        if day_data:
            for code, (amt, name) in day_data.items():
                turnover_sums[code] = turnover_sums.get(code, 0.0) + amt
                turnover_counts[code] = turnover_counts.get(code, 0) + 1
                names[code] = name
            used_dates.append(d)
        if len(used_dates) >= lookback_days:
            break
        time.sleep(0.3)
    avg = pd.Series({c: turnover_sums[c] / turnover_counts[c] for c in turnover_sums},
                     dtype=float)
    return avg, names, used_dates


def build_liquidity_universe(top_n: int = 100, lookback_days: int = 5,
                              as_of: Optional[str] = None,
                              include_tpex: bool = True) -> List[Tuple[str, str, str]]:
    """回傳流動性前top_n名的 [(code, market, name), ...]，market固定"TW"。
    方法：TWSE抓近lookback_days個交易日的成交金額均值；TPEx只有最新一天的
    快照可用，兩邊各自算完後合併排序取前N（混合口徑的限制見模組docstring／
    報告限制章節）。

    include_tpex=False：只取上市（TWSE）。**做 point-in-time 股票池時必須
    關掉上櫃**——TWSE 的 API 吃 trade_date，給 as_of 就真的拿到那天的成交值；
    但 TPEx 的 open API 沒有歷史日期參數，不管 as_of 傳什麼都只會回「呼叫
    當下最新一天」的快照。拿今天的上櫃熱門股去組幾個月前的股票池，等於把
    「現在才紅的股票」放進過去——那是最典型的前視偏誤，而且方向剛好讓回測
    變好看。回測要用中性股票池來消除存活者偏誤時，不能在股票池本身引入
    另一種存活者偏誤，所以寧可只做上市、少掉上櫃的涵蓋範圍，也不要混進
    一份看不出來的污染。
    """
    twse_avg, twse_names, _ = twse_avg_turnover(lookback_days, as_of)

    if include_tpex:
        tpex_data = fetch_tpex_latest_turnover()
    else:
        tpex_data = {}
    tpex_turnover = pd.Series({c: v[0] for c, v in tpex_data.items()}, dtype=float)
    tpex_names = {c: v[1] for c, v in tpex_data.items()}

    names = {**twse_names, **tpex_names}
    combined = pd.concat([twse_avg, tpex_turnover]).sort_values(ascending=False)
    combined = combined[~combined.index.duplicated(keep="first")]
    top_codes = combined.head(top_n).index.tolist()
    return [(c, "TW", names.get(c, c)) for c in top_codes]

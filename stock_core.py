"""
股票技術指標核心計算模組
被 streamlit_app.py 匯入使用，本身不會直接執行。
"""

import threading
import time

import numpy as np
import requests
import pandas as pd

from tw_time import taiwan_today

FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"

# Fugle 的頻率限制不是看單一執行緒送幾次，是看「所有執行緒加總」在同一
# 段時間內送了幾次——就算把 ThreadPoolExecutor 的並行數調低、加了429
# 退避重試，只要好幾個執行緒同時起跑，加總的瞬間速率還是會超標。這裡用
# 一個全域鎖 + 最後呼叫時間，強制「不管幾個執行緒，兩次 Fugle 請求之間
# 至少間隔一段時間」，才是真正卡住整體速率的地方。
# 2026-09-14：自選股清單擴充到 45 檔台股個股後，notify_email.py 每次要
# 抓 90 次分K（60分+5分 x 45檔），0.5秒間隔（約2次/秒）在整份清單跑完前
# 常常撞 429（見通知信裡一大串 Rate limit exceeded），調鬆到 1.2 秒
# （約50次/分鐘）換取「整份清單都抓得到」，犧牲的只是排程多跑幾十秒，
# 對一天一次的通知不影響。若之後仍常撞限，代表帳號方案的額度更低，要
# 再調大這個值。
_fugle_rate_lock = threading.Lock()
_fugle_last_call_at = [0.0]
_FUGLE_MIN_INTERVAL_SEC = 1.2


def _fugle_throttle() -> None:
    with _fugle_rate_lock:
        now = time.monotonic()
        wait = _fugle_last_call_at[0] + _FUGLE_MIN_INTERVAL_SEC - now
        if wait > 0:
            time.sleep(wait)
        _fugle_last_call_at[0] = time.monotonic()


# ------------------------------------------------------------------
# 週期正規化：不同呼叫端會傳「日」「日線」「60」「60分」「60分線」等
# 各種寫法，統一轉成內部使用的 "週"/"日"/"60分"/"5分" 四種 key。
# ------------------------------------------------------------------
_TIMEFRAME_ALIASES = {
    "週": "週", "週線": "週",
    "日": "日", "日線": "日",
    "60": "60分", "60分": "60分", "60分線": "60分",
    "5": "5分", "5分": "5分", "5分線": "5分",
}


def normalize_timeframe(label: str) -> str:
    return _TIMEFRAME_ALIASES.get(label, "日")


# 但丁老師 SOP：各週期關鍵均線不同，斜率比價位本身更重要。
# 週：5MA/20MA/35MA(生死線)　日：5MA/10MA/20MA(月線)/35MA(生死線)/120MA(半年線，
# 用於偵測大跌測支撐的「第二隻腳未破」特殊情境)/240MA(年線，大結構重型支撐)
# 60分：20MA(多空線)/60MA(2026-10-21課程新增，跟20MA組成多空預警區間，
# 見_step2_60min_warning_zone)/120MA(烏龜線，2026-10回測驗證後新增，見
# _step2_60min_turtle_confirm)/240MA(多空貢獻線)　5分：20MA(短線)/240MA、
# 300MA(多空分水嶺，二擇一或並用，依個股流動性或使用習慣；決策邏輯仍以
# 300MA為主要生死線)
TIMEFRAME_MA_PERIODS = {
    "週": (5, 20, 35),
    # 2026-12-10新增60（季線）：老師確認日線60MA「有份量而且不小」，在「大
    # 均線壓小均線」的力道層級裡明確大於5/10/20MA，並有三個作用——大均線壓制
    # 裁決、破35MA後的第一道中繼支撐測試線、「殺破60MA沒彈就直接往120MA走」。
    # 見 sop_rules.yaml entry_rules.ma_naming.daily_ma60_quarterly 的結案說明。
    # 這裡只是把線算出來（前置），那三個作用本身都還沒實作成規則。
    "日": (5, 10, 20, 35, 60, 120, 240),
    "60分": (20, 60, 120, 240),
    # 2026-12-10新增60：老師確認5分60MA是「加減碼點」（站穩20MA試單後若60MA
    # 也站穩＝短線轉折成型的加碼位置；獲利調節或賣飛後回檔測試60MA是接回點）。
    # ⚠️ 課程明確區分它**不是停損線**——正式防守仍看20MA或240~300區間，所以
    # 不要把它接進 KEY_MA / key_ma_down_veto。見 sop_rules.yaml
    # entry_rules.ma_naming.min5_ma60_missing 的結案說明。
    "5分": (20, 60, 240, 300),
}
FAST_MA = {"週": "MA5", "日": "MA5", "60分": "MA20", "5分": "MA20"}
KEY_MA = {"週": "MA35", "日": "MA35", "60分": "MA240", "5分": "MA300"}
# 半年線：只有日線有明確定義（120個交易日約半年），用於「大跌測到重要支撐
# 打出第二隻腳未破」的特殊情境判斷（SOP：可採「帶著鋼盔慢買」）。
HALF_YEAR_MA = {"日": "MA120"}
# 年線：只有日線有明確定義（240個交易日約一年），純粹是大結構重型支撐的
# 標示用途（不像60分/5分的240MA另有生死線/多空貢獻線角色），目前決策邏輯
# 未使用，僅供圖表標註參考。
YEAR_MA = {"日": "MA240"}

# 乖離率門檻：股價偏離關鍵均線超過這個比例（不論多空方向），SOP 規定
# 「嚴禁加碼或摸底」，各週期的正常波動幅度不同，門檻也不同。
DEVIATION_THRESHOLD = {"週": 0.25, "日": 0.20, "60分": 0.10, "5分": 0.06}


# ------------------------------------------------------------------
# 0. 股票代碼對照表：名稱 -> (代碼, 市場類型)
#    市場類型: "TW" = 台股個股/ETF, "INDEX" = 大盤指數, "US" = 美股
# ------------------------------------------------------------------
# 2026-09-30 依使用者指示大幅縮減：固定清單只留「每天都要判讀」的重點
# 標的，不再放單純觀察用的股票。原本的觀察名單改由notify_email.py每週
# 輪替的動態清單取代：法人買賣超排行（institutional_ranking.py）、雷老闆
# YT頻道提及（youtube_stock_mentions.py），都跟這裡的固定清單分開存放，
# 不會混進STOCK_NAME_MAP。
# 2026-12-27 這份清單只是「要判讀哪些代碼」，刻意不帶任何部位資訊——
# 成本、股數那類資料一律只放 data/my_holdings.csv（不進版控，見
# .gitignore 與 notify_email.py 的停損提醒說明）。
STOCK_NAME_MAP = {
    "台積電": ("2330", "TW"),
    "聯電": ("2303", "TW"),
    "華邦電": ("2344", "TW"),
    "金像電": ("2368", "TW"),
    "台光電": ("2383", "TW"),
    "南亞科": ("2408", "TW"),
    "友達": ("2409", "TW"),
    "聯發科": ("2454", "TW"),
    "信邦": ("3023", "TW"),
    "景碩": ("3189", "TW"),
    "嘉澤": ("3533", "TW"),
    "陽程": ("3498", "TW"),
    "永笙-KY": ("4178", "TW"),
    "晶呈科技": ("4768", "TW"),
    "臻鼎-KY": ("4958", "TW"),
    "汎銓": ("6830", "TW"),
    "台燿": ("6274", "TW"),
    "環球晶": ("6488", "TW"),
    "騰輝電子-KY": ("6672", "TW"),
    "永擎": ("7711", "TW"),
    "安葆": ("7792", "TW"),
    "金居": ("8358", "TW"),
    "元大台灣50": ("0050", "TW"),
    "主動統一台股增長": ("00981A", "TW"),
}


# ------------------------------------------------------------------
# 去重股票清單：streamlit_app.py / notify_email.py / pages/*.py 原本都
# 各自複製一份同樣的邏輯（0050／元大台灣50是同一檔，只取第一個名稱），
# 抽成共用函式避免以後改一次要改好幾個地方。
# ------------------------------------------------------------------
def unique_watchlist(name_map: dict = None) -> list:
    name_map = name_map if name_map is not None else STOCK_NAME_MAP
    seen, result = set(), []
    for name, (code, market) in name_map.items():
        key = (code, market)
        if key in seen:
            continue
        seen.add(key)
        result.append((name, code, market))
    return result


# ------------------------------------------------------------------
# 1. 抓取日線資料（FinMind）
# ------------------------------------------------------------------
def fetch_finmind(dataset: str, data_id: str, start_date: str, end_date: str, token: str) -> pd.DataFrame:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    params = {
        "dataset": dataset,
        "data_id": data_id,
        "start_date": start_date,
        "end_date": end_date,
    }
    # 現在會同時平行打好幾個請求，偶爾會遇到單純的網路逾時（不是資料或
    # 代碼有問題），重試一次通常就過了，不用整份清單重跑。
    try:
        resp = requests.get(FINMIND_URL, headers=headers, params=params, timeout=15)
    except requests.exceptions.RequestException:
        resp = requests.get(FINMIND_URL, headers=headers, params=params, timeout=15)

    # FinMind 對無效 token／超額度／參數錯誤，可能回 400 也可能回 200，
    # 但兩種情況都會在 body 裡帶 msg（有時還有 token_tail 方便核對貼的
    # 是不是正確的 token）。要先試著解析 body，不能讓 raise_for_status()
    # 在我們讀到真正原因之前就把例外丟出去，不然只會看到籠統的
    # "400 Client Error"，看不出到底是 token 錯還是別的問題。
    try:
        payload = resp.json()
    except ValueError:
        payload = {}

    if not resp.ok:
        msg = payload.get("msg", resp.text[:200] if resp.text else "未知錯誤")
        token_tail = payload.get("token_tail")
        detail = f"FinMind API 錯誤（HTTP {resp.status_code}）：{msg}"
        if token_tail:
            detail += f"（收到的 token 結尾：{token_tail}）"
        raise RuntimeError(detail)

    if payload.get("status") != 200 and not payload.get("data"):
        raise RuntimeError(f"FinMind API 錯誤（status={payload.get('status')}）：{payload.get('msg', '未知錯誤')}")

    return pd.DataFrame(payload.get("data", []))


def get_stock_data(code: str, market: str, start_date: str, end_date: str, token: str = "") -> pd.DataFrame:
    """
    統一輸出欄位：date, open, max, min, close, volume（INDEX 無 volume，會是 NaN）
    """
    if market == "TW":
        df = fetch_finmind("TaiwanStockPrice", code, start_date, end_date, token)
        if not df.empty:
            df = df.rename(columns={"Trading_Volume": "volume"})

    elif market == "INDEX":
        df = fetch_finmind("TaiwanStockTotalReturnIndex", code, start_date, end_date, token)
        if not df.empty:
            df = df.rename(columns={"price": "close"})
            df["open"] = df["close"]
            df["max"] = df["close"]
            df["min"] = df["close"]
            df["volume"] = pd.NA

    elif market == "US":
        df = fetch_finmind("USStockPrice", code, start_date, end_date, token)
        if not df.empty:
            df = df.rename(columns={
                "Close": "close", "High": "max", "Low": "min",
                "Open": "open", "Volume": "volume",
            })
    else:
        raise ValueError(f"未知的市場類型: {market}")

    if not df.empty:
        df = df.sort_values("date").reset_index(drop=True)
    return df


# ------------------------------------------------------------------
# 1-0b. 日線 -> 週線（不額外呼叫API，直接 resample 已經抓回來的日線）
# ------------------------------------------------------------------
def build_weekly(df_day: pd.DataFrame) -> pd.DataFrame:
    """把日線 resample 成週線，並丟掉「還沒收完」的那根週K。

    唯一的一份實作：原本有五份一模一樣的複製（multi_timeframe_check.
    full_check()、historical_backtest._build_weekly()，加上
    test_combine_weighting_compare / test_scoring_weight_compare /
    test_2609_long_term_short_sync 三支腳本各自又抄一份），另外還有八個
    檔案是從 historical_backtest 或 diagnose_sell_lag 轉手 import 那個
    私有函式。historical_backtest 的 docstring 當初還特別說明「這裡重新
    實作一份是因為 full_check() 的介面綁死了抓到 today」——那個理由在
    full_check 支援 as_of_date 之後就不成立了。複製品只要有人改一份就會
    悄悄分岔，所以收斂到這裡。

    為什麼要丟掉最後一根：如果現在是週一~週四，日線最新一筆會落在「本週
    還沒收完」的週K裡，resample 出來的最後一根其實只有1~4天的資料，拿它
    當「最新一週」判讀長期SOP會失真（把還沒走完的一週當成完整一週）。
    只有日線最後一筆交易日已經到週五（週一=0...週五=4）才視為這週收完、
    保留最後一根；否則捨棄，改用上一根「已經收完」的週K當最新一週。

    成交量：日線 volume 整欄都是 NaN 時（get_stock_data() 對 market=
    "INDEX" 就是這樣填的），resample 的 sum 會把 NaN 加成 0，容易讓
    calc_obv() 以為「有量但量是0」而產生假訊號，這裡改回 NaN。刻意用
    「volume 整欄是不是都 NaN」判斷、不要求呼叫端把 market 一路傳進來：
    兩者對 INDEX 等價，而 calc_obv() 本來就是用同一個判斷。
    """
    if df_day.empty:
        return df_day.copy()

    week_src = df_day.copy()
    week_src["date"] = pd.to_datetime(week_src["date"])
    volume_is_meaningless = "volume" not in week_src.columns or week_src["volume"].isna().all()
    df_week = (
        week_src.set_index("date")
        .resample("W")
        .agg({"open": "first", "max": "max", "min": "min", "close": "last", "volume": "sum"})
        .dropna(subset=["close"])
        .reset_index()
    )
    if not df_week.empty and week_src["date"].iloc[-1].weekday() < 4:
        df_week = df_week.iloc[:-1]
    if volume_is_meaningless:
        df_week["volume"] = pd.NA
    return df_week


# ------------------------------------------------------------------
# 1-1. 抓取分K資料（富果 Fugle 行情 API，60分線/5分線）
# ------------------------------------------------------------------
# 依週期需要的均線長度（60分要算MA240、5分要算MA300）反推最少要回溯幾天，
# 抓寬鬆一點含假日緩衝（實測 100天約可抓到350根60分K、10天約432根5分K）。
_INTRADAY_LOOKBACK_DAYS = {"60": 120, "5": 20}


def get_intraday_data(symbol: str, timeframe: str, fugle_api_key: str,
                       lookback_days: int = None, to_date=None) -> pd.DataFrame:
    """
    抓取跨天的分K歷史資料。
    注意：Fugle 的 intraday.candles 端點只回傳「當天」這一個交易日的K棒，
    資料量不夠算 60分的MA240 / 5分的MA300，所以改用 historical.candles
    帶 from/to 日期區間，才能抓到跨天的歷史分K。

    to_date 帶入時（date 或 'YYYY-MM-DD' 字串），抓取區間的右端釘在那一天，
    不跟著執行當下的日期跑——給 multi_timeframe_check.full_check() 把
    intraday 對齊「日K最後一根的交易日」用，讓長期判讀與執行時刻無關
    （見該處註解與 test_intraday_pinned_to_data_date.py）。預設 None＝沿用
    舊行為抓到今天，短線頁面(pages/1_短線進場.py)要的就是即時盤中資料。

    「今天」一律從 tw_time.taiwan_today() 拿，不用 date.today()：
    GitHub Actions runner 是UTC，台灣清晨00:00~08:00執行時UTC日期會是台灣
    的前一天，抓取區間會整段偏掉（見 tw_time.py 開頭說明）。
    """
    from datetime import date, timedelta

    from fugle_marketdata import RestClient

    if lookback_days is None:
        lookback_days = _INTRADAY_LOOKBACK_DAYS.get(timeframe, 30)

    client = RestClient(api_key=fugle_api_key)
    today = date.fromisoformat(str(to_date)[:10]) if to_date else taiwan_today()

    # Fugle 對短時間內大量請求會回 429 Rate limit，而且是看「所有執行緒
    # 加總」的速率，不是單一執行緒送幾次——所以每次真正發送請求前都要
    # 先過 _fugle_throttle() 這個全域節流閥，才能真的把整體速率壓下來；
    # 光靠降低 ThreadPoolExecutor 的並行數或失敗後重試，還是會一開始就
    # 好幾個執行緒同時衝出去，一樣撞429。退避時間也拉長一點（2/4/8/16/32秒），
    # 給 Fugle 的流量窗口真正重置的時間。
    max_attempts = 5
    resp = None
    last_exc = None
    for attempt in range(max_attempts):
        _fugle_throttle()
        try:
            resp = client.stock.historical.candles(
                symbol=symbol,
                timeframe=timeframe,
                **{"from": str(today - timedelta(days=lookback_days)), "to": str(today)},
            )
            break
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if "429" not in str(exc) and "Rate limit" not in str(exc):
                raise
            if attempt < max_attempts - 1:
                time.sleep(2 ** (attempt + 1))  # 2s, 4s, 8s, 16s, 32s
    if resp is None:
        # SDK 丟出的原始例外訊息會帶完整 URL 與 JSON Response（一大串不利
        # 閱讀），重試全部用盡後改丟簡短、好辨識的錯誤，避免這坨原始文字
        # 一路傳到 notify_email.py 的通知信裡。
        if last_exc is not None and ("429" in str(last_exc) or "Rate limit" in str(last_exc)):
            raise RuntimeError(
                f"Fugle API 429 Rate limit exceeded（{symbol} {timeframe}分線，"
                f"已重試{max_attempts}次仍失敗）"
            ) from last_exc
        raise last_exc

    data = resp.get("data", []) if isinstance(resp, dict) else resp

    df = pd.DataFrame(data)
    if df.empty:
        return df

    df = df.rename(columns={"high": "max", "low": "min"})
    df = df.sort_values("date").reset_index(drop=True)
    return df


# ------------------------------------------------------------------
# 2-0. 分K的「當日開盤價」
# ------------------------------------------------------------------
# 為什麼要單獨算：四關價的「今開」在日線上就是當天的open，但在分K序列上
# df["open"] 是**那一根分K自己的**開盤價，「昨高/昨低」也只是前一根分K的
# 高低——拿去當四關價完全是錯的值（這也是 four_key_prices.
# applicable_timeframes 只有["日"]的原因，那個限制是正確的防護）。
# 但但丁老師講5分線操作時明確說要「優先看當日四關價（今開）」，所以分K
# 需要一個真正的當日開盤價。Fugle 回傳的 date 是完整時間戳
# （2026-12-10T09:00:00.000+08:00），所以直接取「同一個交易日第一根分K的
# open」就是當日開盤價，不需要跨週期把日線資料餵進來。
# 只在分K（60分/5分）計算；日線/週線不需要（那裡的open本身就是當日開盤）。
# ------------------------------------------------------------------
def calc_intraday_day_open(df: pd.DataFrame) -> pd.DataFrame:
    """為分K序列加上「當日開盤」與「當日最低」欄位。
    當日開盤＝同一交易日第一根K棒的open；當日最低＝同一交易日**累積到這根
    為止**的最低價（cummin）。
    ⚠️ 當日最低刻意用 cummin 而不是整天的 min：整天的 min 會把當天稍後才
    發生的低點算進來，在逐根回測時就是偷看未來（look-ahead bias）。cummin
    在每一根上的值，就是那一刻真正已知的當日最低。
    date 無法解析成時間戳時不加欄位，呼叫端用 .get() 取值自然會是 None。"""
    df = df.copy()
    if "date" not in df.columns or df.empty:
        return df
    stamps = pd.to_datetime(df["date"], errors="coerce", utc=True)
    if stamps.isna().all():
        return df
    trading_day = stamps.dt.tz_convert("Asia/Taipei").dt.date
    df["當日開盤"] = df.groupby(trading_day)["open"].transform("first")
    df["當日最低"] = df.groupby(trading_day)["min"].cummin()
    return df


# ------------------------------------------------------------------
# 2. 四關價
# ------------------------------------------------------------------
def calc_four_key_prices(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["昨高"] = df["max"].shift(1)
    df["昨低"] = df["min"].shift(1)
    df["昨收"] = df["close"].shift(1)
    df["今開"] = df["open"]
    return df


# ------------------------------------------------------------------
# 3. 均線 MA + 斜率判斷
# ------------------------------------------------------------------
def calc_ma(df: pd.DataFrame, periods=(5, 10, 20, 35)) -> pd.DataFrame:
    df = df.copy()
    for p in periods:
        df[f"MA{p}"] = df["close"].rolling(window=p).mean()
    return df


def ma_slope(df: pd.DataFrame, ma_col: str, lookback: int = 3) -> str:
    if ma_col not in df.columns or len(df) < lookback + 1:
        return "資料不足"
    recent = df[ma_col].dropna()
    if len(recent) < lookback + 1:
        return "資料不足"
    diff = recent.iloc[-1] - recent.iloc[-1 - lookback]
    if pd.isna(diff):
        return "資料不足"
    # 門檻用「近期一段視窗的平均絕對值」當基準，不要只看最新一筆的絕對值：
    # 像OBV_MA這種會穿越零軸的累積指標，剛好走到接近零的時候，用單一筆
    # 的絕對值當基準會讓門檻跟著萎縮到幾乎是0，一點點噪音就會被誤判成
    # 上揚/下彎（見code-review發現的bug）。改用近期視窗的平均絕對值當
    # 尺度，比較能代表這段序列「正常」的波動幅度，不會因為單一時間點
    # 剛好接近零就讓門檻整個失真；對本來就穩定成長、不太可能剛好貼零的
    # 價格均線(MA5/MA20等)，這個改法跟原本的行為幾乎沒有差異。
    scale_window = recent.tail(max(lookback + 1, 20))
    threshold = scale_window.abs().mean() * 0.001
    if diff > threshold:
        return "上揚"
    elif diff < -threshold:
        return "下彎"
    else:
        return "走平"


# ------------------------------------------------------------------
# 均線三態序列：這條均線是否走完「下彎 → 平緩 → 上揚」？
# ------------------------------------------------------------------
# 2026-12-10新增。ma_slope() 只比兩個點（現在 vs lookback根前），回傳三態但
# **不驗證序列**——「剛從下彎直接跳到上揚」跟「走完三態才上揚」在它眼裡完全
# 一樣。而老師明確說看斜率不能只「近看」幾根就以為要翻揚，必須「遠看」確認
# 均線先經歷「測試 → 平緩 → 再扭上去」的過程（見 sop_rules.yaml 的
# entry_rules.ma_projection_bars 與 add_position.first_gen_ma (b)③ 結案說明）。
#
# ⚠️ 目前沒有任何規則呼叫它——那兩條規則本身還是pending。這是前置，跟補算
# 日線/5分MA60 同一個性質：先把能力做出來，規則填齊時才不用連帶改這裡。
# ------------------------------------------------------------------
def ma_slope_state_series(df: pd.DataFrame, ma_col: str, lookback: int = 3) -> pd.Series:
    """逐根回傳均線斜率三態（"上揚"／"下彎"／"走平"），資料不足處為 None。

    門檻算法刻意跟 ma_slope() 一致（近期視窗平均絕對值 × 0.001），這樣同一
    根K棒上兩個函式不會給出矛盾的答案。
    """
    if ma_col not in df.columns:
        return pd.Series([None] * len(df), index=df.index, dtype=object)
    ma = df[ma_col]
    diff = ma - ma.shift(lookback)
    scale_window = max(lookback + 1, 20)
    threshold = ma.abs().rolling(window=scale_window, min_periods=1).mean() * 0.001
    out = pd.Series([None] * len(df), index=df.index, dtype=object)
    valid = diff.notna() & threshold.notna()
    out[valid & (diff > threshold)] = "上揚"
    out[valid & (diff < -threshold)] = "下彎"
    out[valid & (diff <= threshold) & (diff >= -threshold)] = "走平"
    return out


def ma_turned_up_through_flat(df: pd.DataFrame, ma_col: str, lookback: int = 3,
                               window: int = 20) -> bool:
    """最近 window 根內，這條均線是否**走完**「下彎 → 平緩 → 上揚」？

    條件：目前是上揚，往回走找得到走平段，再往回找得到下彎段——三個階段
    必須按這個順序出現。只要其中一段找不到就回 False，代表那個「上揚」還
    沒有走完老師說的三態過程、不能當真。

    window 預設20根：要「遠看」才看得出三態，近看幾根本來就是這條函式要
    擋掉的東西。這個數字不是老師給的（老師沒給根數，見 ma_projection_bars
    結案說明），是本repo取的觀察窗，必要時由呼叫端覆寫。
    """
    states = ma_slope_state_series(df, ma_col, lookback=lookback)
    recent = [x for x in states.tail(window).tolist() if x is not None]
    if not recent or recent[-1] != "上揚":
        return False

    i = len(recent) - 1
    while i >= 0 and recent[i] == "上揚":        # 目前這段上揚
        i -= 1
    if i < 0 or recent[i] != "走平":              # 上揚之前必須先走平
        return False
    while i >= 0 and recent[i] == "走平":        # 整段走平
        i -= 1
    return i >= 0 and recent[i] == "下彎"         # 走平之前必須先下彎



# ------------------------------------------------------------------
# 4. MTM
# ------------------------------------------------------------------
def calc_mtm(df: pd.DataFrame, period: int = 10, ma_period: int = 10) -> pd.DataFrame:
    df = df.copy()
    df["MTM"] = df["close"] - df["close"].shift(period)
    df["MTM_MA"] = df["MTM"].rolling(window=ma_period).mean()
    return df


# ------------------------------------------------------------------
# 5. MACD
# ------------------------------------------------------------------
def calc_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    df = df.copy()
    ema_fast = df["close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["close"].ewm(span=slow, adjust=False).mean()
    df["DIF"] = ema_fast - ema_slow
    df["MACD_signal"] = df["DIF"].ewm(span=signal, adjust=False).mean()
    df["MACD_hist"] = (df["DIF"] - df["MACD_signal"]) * 2
    return df


# ------------------------------------------------------------------
# 6. OBV
# ------------------------------------------------------------------
def calc_obv(df: pd.DataFrame, ma_period: int = 20) -> pd.DataFrame:
    """
    向量化版本（原本是逐列 Python for 迴圈，資料一多會很慢）：
    股價漲加量、跌減量、平盤不變，等於「漲跌方向 x 成交量」的累加。
    """
    df = df.copy()
    if df["volume"].isna().all():
        df["OBV"] = pd.NA
        df["OBV_MA"] = pd.NA
        return df

    volume = df["volume"].fillna(0)
    direction = np.sign(df["close"].diff().fillna(0))
    df["OBV"] = (direction * volume).cumsum()
    df["OBV_MA"] = df["OBV"].rolling(window=ma_period).mean()
    return df


# ------------------------------------------------------------------
# 7. 計算 CCI（順序型指標，配合 MTM 作為三代領先指標）
# ------------------------------------------------------------------
def calc_cci(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    df = df.copy()
    typical_price = (df["max"] + df["min"] + df["close"]) / 3
    sma = typical_price.rolling(window=period).mean()
    # raw=True 讓 rolling().apply() 傳 numpy array 而不是 Series 進 lambda，
    # 資料量大時快非常多（不用每個窗口都包一層 Series）。
    mean_deviation = typical_price.rolling(window=period).apply(
        lambda x: np.abs(x - x.mean()).mean(), raw=True
    )
    df["CCI"] = (typical_price - sma) / (0.015 * mean_deviation)
    return df

# ------------------------------------------------------------------
# 8. KD
# ------------------------------------------------------------------
def calc_kd(df: pd.DataFrame, n: int = 9, m1: int = 3, m2: int = 3,
            k_col: str = "K", d_col: str = "D") -> pd.DataFrame:
    """
    向量化版本（原本是逐列 Python for 迴圈）。
    K[i] = K[i-1]*(1-1/m1) + RSV[i]/m1 這個遞迴式，數學上就是 alpha=1/m1 的
    EWM（指數加權平均，adjust=False）。原本第0筆固定用種子值50（不看
    RSV[0]），所以把序列第0筆換成50再套 EWM，跟原本逐列迴圈的結果
    完全等價，只是不用真的跑 Python for 迴圈。D 同理，用 K 當輸入、alpha=1/m2。

    n：RSV回看窗口（舊稱period）。m1：K值平滑權值（RSVt權值）。m2：D值
    平滑權值（Kt權值）。預設(9,3,3)/K/D欄位是台股軟體慣用的KDJ設定，
    呼叫端不帶參數時行為跟泛化前完全相同。k_col/d_col讓呼叫端可以同時
    並存多組不同參數的KD（例如KD(9,3,3)跟KD(36,5,5)），不互相覆蓋。
    """
    df = df.copy()
    low_min = df["min"].rolling(window=n).min()
    high_max = df["max"].rolling(window=n).max()
    denom = (high_max - low_min).replace(0, np.nan)
    rsv = ((df["close"] - low_min) / denom * 100).fillna(50.0)

    if len(df) > 0:
        rsv.iloc[0] = 50.0
    k = rsv.ewm(alpha=1 / m1, adjust=False).mean()

    k_seeded = k.copy()
    if len(df) > 0:
        k_seeded.iloc[0] = 50.0
    d = k_seeded.ewm(alpha=1 / m2, adjust=False).mean()

    df[k_col] = k
    df[d_col] = d
    return df


def calc_bbi(df: pd.DataFrame, periods=(3, 6, 12, 24)) -> pd.DataFrame:
    """
    BBI（多空指標）：SOP 裡 5分線因 OBV 易鈍化，改用 BBI 做量價/趨勢過渡確認。
    定義：多組均線的平均值（預設 3/6/12/24 期），本身仍以均線+MACD為主，BBI是輔助。
    """
    df = df.copy()
    mas = [df["close"].rolling(window=p).mean() for p in periods]
    df["BBI"] = sum(mas) / len(mas)
    return df


def run_all_indicators(df: pd.DataFrame, timeframe_label: str = "日") -> pd.DataFrame:
    """
    一次跑完全部指標計算，回傳完整 DataFrame。
    timeframe_label：「週」「日」「60分」「5分」（或對應的「週線」「日線」「60分線」
    「5分線」「60」「5」等寫法），決定均線要用哪組週期（依 SOP：
    週 5/20/35、日 5/10/20/35/120/240、60分 20/240、5分 20/240/300）。
    """
    tf = normalize_timeframe(timeframe_label)
    df = calc_four_key_prices(df)
    if tf in ("60分", "5分"):
        # 分K專用的真正「當日開盤價」，見 calc_intraday_day_open 的註解
        df = calc_intraday_day_open(df)
    df = calc_ma(df, periods=TIMEFRAME_MA_PERIODS[tf])
    df = calc_mtm(df)
    df = calc_macd(df)
    df = calc_obv(df)
    df = calc_bbi(df)
    df = calc_cci(df, period=12)   # CCI，配合MTM作為三代領先指標；2026-10-30課程更新參數14→12
    df = calc_kd(df)   # 既有 KD(9,3,3) -> K/D 欄位，週線規則(_step2_weekly_kd_golden_cross)用這組
    df = calc_kd(df, n=36, m1=5, m2=5, k_col="K365", d_col="D365")  # 新增 KD(36,5,5)，供日/60分/5分的Double Check用
    return df

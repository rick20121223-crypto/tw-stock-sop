"""
多週期整合判讀：一次抓 日/週/60分/5分，跑完整SOP，套用跨週期整合邏輯。

用法（在你的專案資料夾內執行）：
    python3 multi_timeframe_check.py 2330 TW 你的FinMind_Token 你的Fugle_Key
"""
import sys
from datetime import date
import pandas as pd

import intraday_archive as iar
from stock_core import (
    TIMEFRAME_MA_PERIODS,
    build_weekly,
    get_stock_data,
    get_intraday_data,
    run_all_indicators,
)
from sop_decision import evaluate_timeframe, combine_timeframes

# 各週期「指標算得出來」所需的最少K棒數＝那個週期最長的那條均線。低於這個
# 數字時，該週期的生死線（KEY_MA：週/日 MA35、60分 MA240、5分 MA300）會是
# NaN，判讀等於少了最重要的那一層依據。
_REQUIRED_BARS = {tf: max(periods) for tf, periods in TIMEFRAME_MA_PERIODS.items()}


def _timeframe_status(timeframe: str, bar_count: int, included: bool,
                       state: str = None, reason: str = None) -> dict:
    """單一週期的資料狀態。狀態值：
    充足／不足（有資料但算不出生死線）／缺資料（一根都沒有）／
    失敗（抓取或計算過程丟例外，原因帶在「原因」欄）／
    不適用（這個市場本來就沒有這個週期）。
    `納入判讀`＝這個週期有沒有真的進到 combine_timeframes()。"""
    need = _REQUIRED_BARS[timeframe]
    if state is None:
        if bar_count <= 0:
            state = "缺資料"
        elif bar_count < need:
            state = "不足"
        else:
            state = "充足"
    status = {"狀態": state, "根數": bar_count, "需要根數": need, "納入判讀": included}
    if reason:
        status["原因"] = reason
    return status


def _shortfall_caveats(data_status: dict) -> list:
    """把「有缺、而且因此沒納入判讀」的週期轉成白話但書。

    ⚠️ 這是刻意的誠實降級，跟 sop_decision._cross_tf_add_pressure() 的
    unverified_tfs 同一個精神：沒有資料**不等於**那個週期沒問題，靜默放行
    才是危險的方向。PRODUCT.md 原則5：給不熟技術指標的人看的結論要有白話
    說明，所以這裡不只丟根數。

    「不適用」不列入——那是產品本來就限定的範圍（60分/5分只支援台股個股/
    ETF，見 PRODUCT.md），不是資料出了問題。
    """
    out = []
    for timeframe, status in data_status.items():
        if status["納入判讀"] or status["狀態"] == "不適用":
            continue
        if status["狀態"] == "失敗":
            out.append(
                f"{timeframe}：資料處理失敗（{status.get('原因', '未知原因')}），"
                f"本次判讀沒有納入{timeframe}——這不等於{timeframe}沒問題，"
                "進場前請自行確認這個週期"
            )
        elif status["根數"] <= 0:
            out.append(
                f"{timeframe}：完全沒有這一檔的K棒（{status.get('原因', '沒有資料')}），"
                f"本次判讀沒有納入{timeframe}"
                f"——這不等於{timeframe}沒問題，進場前請自行確認這個週期"
            )
        else:
            out.append(
                f"{timeframe}：只有 {status['根數']} 根K棒、需要 {status['需要根數']} 根"
                f"才算得出這個週期的生死線，本次判讀沒有納入{timeframe}"
                f"——這不等於{timeframe}沒問題，進場前請自行確認這個週期"
            )
    return out


def full_check(stock_id: str, market: str, api_token: str, fugle_api_key: str,
               start_date: str = "2024-01-01", include_dataframes: bool = False,
               as_of_date: str = None) -> dict:
    """
    include_dataframes=True 時，回傳結果裡會多一個「原始資料」欄位，帶各
    週期算完指標後的完整 DataFrame（給要畫K線圖的頁面用，例如
    pages/3_多週期整合分析.py）。預設 False，因為 streamlit_app.py／
    notify_email.py 這種一次跑整份清單（40幾檔）的地方只需要文字結論，
    帶著一堆DataFrame在記憶體裡跑很浪費。

    as_of_date（'YYYY-MM-DD'）：回測用。指定時，日/週/60分/5分**一律只用
    當天及以前的資料**，結論等同「如果那天收盤後跑這支程式會得到什麼」。
    預設 None＝維持現行行為（抓到今天）。兩點差異要知道：

    ① 分K來源不同。as_of_date=None 走 Fugle 即時抓取；指定 as_of_date 時
       改讀 data/intraday_60|5/ 的封存檔（見 intraday_archive.py），**完全
       不打 Fugle**。理由是可重現：Fugle 的歷史分K是會往前滑掉的滾動視窗，
       同一個 as_of 今天跟明天抓到的深度不一樣，回測結論就不可重複；封存檔
       是永久紀錄。所以 as_of_date 模式下 fugle_api_key 不會被用到。

    ② 分K歷史不足時的處理不同。as_of_date 模式下，分K根數少於該週期最長
       均線所需（60分 240、5分 300）就**不納入判讀**，並在「週期資料狀態」
       與「資料不足但書」明確標示——不是靜默略過。這很重要：封存檔逐檔覆蓋
       度差很多（法人/YT 輪替清單裡後來才進來的檔只有幾天），把只有 120 根
       的5分線當成有效判讀，等於拿一條算不出來的生死線在做結論。
       as_of_date=None 的線上路徑維持原行為（照樣納入），只是現在會把狀態
       記下來，不再完全無聲。

    回傳值新增兩個欄位（既有欄位一個都沒動，「最終建議」更是一個字都不改
    ——classify_final() 是純字串比對，動它就會改變 signal_log.csv 的分類）：
      「週期資料狀態」：{週期: {狀態, 根數, 需要根數, 納入判讀, 原因?}}
      「資料不足但書」：白話但書字串清單，給通知信/頁面顯示用
    """
    verdicts = {}
    dataframes = {}
    data_status = {}

    # --- 日線 ---
    end_date = str(as_of_date)[:10] if as_of_date else str(date.today())
    df_day = get_stock_data(stock_id, market, start_date, end_date, api_token)
    if as_of_date and not df_day.empty:
        # FinMind 的 end_date 是伺服器端行為，本地再切一次才是我們自己保證
        # 的不變量（也擋掉呼叫端給了更寬區間、或日後換資料源的情形）。
        df_day = df_day[df_day["date"].astype(str) <= end_date].reset_index(drop=True)
    if df_day.empty:
        if as_of_date:
            raise ValueError(
                f"日線資料為空：{stock_id} / {market} 在 {end_date} 當天及以前沒有任何K棒"
                "（可能是 as_of_date 早於這檔的上市日，或代碼/市場填錯）"
            )
        raise ValueError(f"日線資料為空，請確認代碼 {stock_id} / 市場 {market} 是否正確")
    df_day = run_all_indicators(df_day, "日")
    # intraday 的抓取區間要釘在這根日K的交易日，不能跟著執行當下的日期跑
    # （見下方60分/5分區塊註解）。FinMind 的日線不含進行中的當日K棒，所以
    # 這個日期本身就是「最後一個已收完的盤」。as_of_date 模式下它會是
    # as_of_date 當天或之前最近的一個交易日（as_of 落在假日就是前一個交易日）。
    data_date = str(df_day.iloc[-1]["date"])[:10]
    verdicts["日"] = evaluate_timeframe(df_day, "日")
    dataframes["日"] = df_day
    # 日線/週線即使暖身不足也照樣納入判讀（維持現行行為）：日線是這支函式的
    # 必要輸入，沒有它上面就已經 raise 了。狀態仍然記錄下來，讓呼叫端看得到
    # 「這個結論是在多長的歷史上算出來的」。
    data_status["日"] = _timeframe_status("日", len(df_day), included=True)

    # --- 週線（用日線 resample，不額外呼叫API）---
    # 未收完週K的捨棄規則、INDEX成交量改回NaN的理由，都在 build_weekly()
    # 的 docstring；這裡不再各自複製一份（原本全repo有五份一樣的程式碼）。
    df_week = build_weekly(df_day)
    df_week = run_all_indicators(df_week, "週")
    verdicts["週"] = evaluate_timeframe(df_week, "週")
    dataframes["週"] = df_week
    data_status["週"] = _timeframe_status("週", len(df_week), included=True)

    # --- 60分 / 5分：只有台股個股/ETF支援（跟 streamlit_app.py 的限制一致）。
    #     intraday 一律釘在 data_date（最後一個已收完的盤），不抓進行中的
    #     當日盤——否則長期分類會變成 (日K, 執行當下幾點幾分) 的函數：
    #     2026-12-02 診斷發現 signal_log.csv 裡 2026-10-22 中鋼2002 同為收盤
    #     19.55 卻記到「觀望」與「買進」各一筆（同日同價反向衝突共587次），
    #     原因就是三個備援cron各自在盤中不同時刻跑、60分/5分還在跳動。
    #     notify.yml 的168次schedule run延遲中位數2.7小時、68%落在台灣盤中，
    #     排程時機無法依賴，所以改成讓結論與執行時刻無關。
    #     短線頁面(pages/1_短線進場.py)不釘、要的就是即時盤中資料。
    if market != "TW":
        for tf in ("60分", "5分"):
            data_status[tf] = _timeframe_status(
                tf, 0, included=False, state="不適用",
                reason=f"market={market}，60分/5分只支援台股個股/ETF")
    elif as_of_date:
        # 回測路徑：讀封存檔，根數不夠就不納入判讀（見 docstring ②）
        for tf, archive_key in (("60分", "60"), ("5分", "5")):
            bars = iar.bars_as_of(archive_key, stock_id, data_date)
            if len(bars) >= _REQUIRED_BARS[tf]:
                df_i = run_all_indicators(bars, tf)
                verdicts[tf] = evaluate_timeframe(df_i, tf)
                dataframes[tf] = df_i
                data_status[tf] = _timeframe_status(tf, len(bars), included=True)
            else:
                data_status[tf] = _timeframe_status(
                    tf, len(bars), included=False,
                    reason=f"封存檔在 {data_date} 當天及以前只有這些K棒")
    elif fugle_api_key:
        for tf, fugle_key in (("60分", "60"), ("5分", "5")):
            # try 的涵蓋範圍刻意維持跟改版前一樣（抓取＋算指標＋判讀整段都
            # 包住）：分K是輔助週期，任何一步出問題都不該讓整個分析掛掉。
            # 唯一的差別是 except 不再只是 `pass`——那會讓呼叫端完全分不出
            # 「沒資料」跟「有資料但不偏空」，失敗原因現在記進資料狀態。
            try:
                df_i = get_intraday_data(stock_id, fugle_key, fugle_api_key, to_date=data_date)
                if df_i.empty:
                    data_status[tf] = _timeframe_status(tf, 0, included=False)
                    continue
                bar_count = len(df_i)
                df_i = run_all_indicators(df_i, tf)
                verdicts[tf] = evaluate_timeframe(df_i, tf)
                dataframes[tf] = df_i
                # 線上路徑刻意維持現行行為：根數不足照樣納入判讀，只是狀態會
                # 記成「不足」讓呼叫端看得到。要改成跟回測一樣排除，是會動到
                # 線上結論的行為變更，不在這次範圍。
                data_status[tf] = _timeframe_status(tf, bar_count, included=True)
            except Exception as exc:  # noqa: BLE001
                data_status[tf] = _timeframe_status(
                    tf, 0, included=False, state="失敗", reason=str(exc))
    else:
        for tf in ("60分", "5分"):
            data_status[tf] = _timeframe_status(
                tf, 0, included=False, reason="未提供 Fugle API Key")

    result = combine_timeframes(verdicts)
    latest_close = df_day.iloc[-1]["close"]
    result["收盤"] = float(latest_close) if pd.notna(latest_close) else None
    # 日線最後一根K棒的實際交易日期（不是呼叫當下的系統日期）。週末/盤前
    # 重跑會抓到同一根日K，這個欄位讓呼叫端（notify_email.py）能判斷這批
    # 資料其實還是同一個交易日，避免把它當成新的一天重複記進signal_log。
    result["資料日期"] = str(df_day.iloc[-1]["date"])
    result["週期資料狀態"] = data_status
    # 但書刻意放在頂層而不是塞進「各週期明細」：缺資料的週期在明細裡根本
    # 沒有條目可以掛（它沒有進 verdicts）。有條目的週期由 sop_decision 那層
    # 自己掛但書，這裡不重複。
    result["資料不足但書"] = _shortfall_caveats(data_status)
    if include_dataframes:
        result["原始資料"] = dataframes
    return result


def print_result(result: dict) -> None:
    print("=" * 50)
    print("最終建議：", result["最終建議"])
    print("=" * 50)
    for tf, d in result["各週期明細"].items():
        print(f"[{tf}] {d['結論']}（信心：{d['信心']}）")
        for r in d["理由"]:
            print(f"   - {r}")
        for c in d["但書"]:
            print(f"   ⚠️ {c}")
        print()


if __name__ == "__main__":
    if len(sys.argv) < 5:
        print("用法: python3 multi_timeframe_check.py <股票代碼> <市場TW/INDEX/US> <FinMind Token> <Fugle Key>")
        sys.exit(1)
    stock_id, market, api_token, fugle_api_key = sys.argv[1:5]
    result = full_check(stock_id, market, api_token, fugle_api_key)
    print_result(result)

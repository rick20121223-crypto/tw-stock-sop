"""full_check(as_of_date=...) 不可以偷看未來：在資料尾端加入未來K棒之後，
as_of_date 當天的結論必須一個字都不變。

為什麼這是整個回測框架的地基測試：回測的全部意義就是「假裝那天是今天」。
只要任何一個週期多看了一根未來的K棒，算出來的績效就是假的，而且是**往好
的方向**假（偷看未來一定讓結果變好看），不會有人察覺哪裡不對。這種錯誤沒
有症狀，只有一個看起來很棒的回測報告——所以必須有測試把它釘死。

四個週期各自有不同的洩漏途徑，都要測：
  日線  ——FinMind 的 end_date 是伺服器端行為，本地沒再切一次就會整段漏進來
  週線  ——由日線 resample 而來，但「這一週收完了沒」本身就跟 as_of 有關：
          多一根未來日K可能讓原本該捨棄的未收完週K變成「已收完」
  60分/5分——封存檔是一天一個檔，切片條件寫錯（例如用 < 而不是 <=、或忘了
          比交易日）就會把隔天的盤拉進來

另外刻意包含兩個「這組資料真的有在測東西」的護欄：
  ① 正對照：同一組資料把 as_of 推到未來K棒之後，結論必須**真的不一樣**。
     否則這支測試可能只是因為合成資料太溫和而恆真——兩邊都沒變化的測試
     看起來是綠的，其實什麼都沒驗證到。
  ② 型態偵測要真的被跑到：sop_decision._find_pivot_points() 用了
     rolling(center=True)，是整份程式碼裡**唯一**往後看的地方
     （historical_backtest.py 的 docstring 當初就是為它掛了「有一點點資料
     洩漏」的免責聲明）。單調爬升的合成資料根本不會產生擺動高低點，型態
     偵測不會觸發，那條路徑就等於沒測到。_zigzag() 那組資料是用來把它逼
     出來的，而且測試會檢查「理由/但書裡真的出現平台或型態」，fixture 哪天
     變得太平滑而不再觸發時會直接紅，不會默默失去涵蓋範圍。

不打任何 API：日線用合成資料餵進去，分K寫進 tmp 目錄當封存檔（而且是走
production 的 intraday_archive.collect()/flush() 寫的，不是自己拼檔案格式）。
"""
import copy

import numpy as np
import pandas as pd
import pytest

import intraday_archive as iar
import multi_timeframe_check as mtc

CODE = "2330"
# as_of 當天。2026-12-16 是星期三——刻意選週中，這樣「未收完的那一週要捨棄」
# 的規則一定會被觸發到（週五的話那一週已收完，測不到這條）。
AS_OF = "2026-12-16"


def _daily(end: str, periods: int, start_price: float = 100.0, step: float = 0.2):
    idx = pd.bdate_range(end=end, periods=periods)
    base = pd.Series(range(periods), dtype=float) * step + start_price
    return pd.DataFrame({
        "date": [d.strftime("%Y-%m-%d") for d in idx],
        "open": base, "max": base + 1.0, "min": base - 1.0, "close": base,
        "volume": [1000.0 + i for i in range(periods)],
    })


def _daily_crash(after: pd.DataFrame, days: int = 12, drop_pct: float = 0.06):
    """接在 after 後面的「未來」日K：連續重挫。

    刻意做得很劇烈：未來K棒如果只是溫和延續，就算真的漏進來也可能不改變
    分類，那這支測試會變成恆真。要讓「有沒有漏」在結論上看得出差別。
    """
    last_date = pd.Timestamp(after["date"].iloc[-1])
    idx = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=days)
    price = float(after["close"].iloc[-1])
    rows = []
    for d in idx:
        price = round(price * (1 - drop_pct), 2)
        rows.append({"date": d.strftime("%Y-%m-%d"), "open": price * 1.01,
                      "max": price * 1.02, "min": price * 0.99, "close": price,
                      "volume": 5000.0})
    return pd.DataFrame(rows)


def _intraday_bars(days, bars_per_day: int, start_hour: int, minutes_step: int,
                    start_price: float = 100.0, step: float = 0.05):
    """依 production 的欄位格式產生跨天分K（date 是帶時區的完整時間戳，
    跟 Fugle 回傳一致）。"""
    rows = []
    price = start_price
    for day in days:
        for i in range(bars_per_day):
            stamp = (pd.Timestamp(f"{day} {start_hour:02d}:00:00")
                     + pd.Timedelta(minutes=minutes_step * i))
            price += step
            rows.append({
                "date": stamp.strftime("%Y-%m-%dT%H:%M:%S.000+08:00"),
                "open": price, "max": price + 0.5, "min": price - 0.5,
                "close": price, "volume": 100.0,
            })
    return pd.DataFrame(rows)


def _trading_days(end: str, periods: int):
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range(end=end, periods=periods)]


@pytest.fixture
def archive(tmp_path, monkeypatch):
    """把封存目錄導到 tmp，並提供「再追加幾天」的工具。"""
    monkeypatch.setattr(iar, "DATA_DIR", tmp_path)
    iar.clear_cache()
    iar.flush()  # 清掉前一個測試可能殘留的緩衝

    def write(days_60, days_5):
        # 60分：一天5根（09:00~13:00）；5分：一天54根（09:00~13:25）
        iar.collect(_intraday_bars(days_60, 5, 9, 60), "60", CODE)
        iar.collect(_intraday_bars(days_5, 54, 9, 5), "5", CODE)
        iar.flush()

    yield write
    iar.clear_cache()
    iar.flush()


def _run(monkeypatch, df_day, as_of=AS_OF):
    """跑 full_check，日線用傳進來的合成資料（含未來K棒就看它會不會切掉）。"""
    monkeypatch.setattr(mtc, "get_stock_data", lambda *a, **k: df_day.copy())
    result = mtc.full_check(CODE, "TW", "token", "", "2024-01-01", as_of_date=as_of)
    # 「原始資料」沒帶（include_dataframes 預設 False），其餘整包比對
    return copy.deepcopy(result)


def _assert_same(before: dict, after: dict, what: str):
    assert before.keys() == after.keys(), f"{what}：回傳欄位變了"
    for key in before:
        assert before[key] == after[key], (
            f"{what}：『{key}』在加入未來K棒後變了\n"
            f"  加入前：{before[key]}\n  加入後：{after[key]}"
        )


def test_future_daily_bars_do_not_change_the_as_of_conclusion(archive, monkeypatch):
    """日線＋週線：資料尾端接上12根重挫的未來日K，as_of 當天結論不能變。"""
    archive(_trading_days(AS_OF, 60), _trading_days(AS_OF, 10))

    df_day = _daily(AS_OF, 400)
    before = _run(monkeypatch, df_day)

    extended = pd.concat([df_day, _daily_crash(df_day)], ignore_index=True)
    after = _run(monkeypatch, extended)

    _assert_same(before, after, "加入未來日K")


def test_future_intraday_bars_do_not_change_the_as_of_conclusion(archive, monkeypatch):
    """60分/5分：封存檔多出 as_of 之後的交易日，as_of 當天結論不能變。"""
    archive(_trading_days(AS_OF, 60), _trading_days(AS_OF, 10))

    df_day = _daily(AS_OF, 400)
    before = _run(monkeypatch, df_day)
    assert before["週期資料狀態"]["60分"]["納入判讀"], "前提沒成立：60分應該有足夠K棒"
    assert before["週期資料狀態"]["5分"]["納入判讀"], "前提沒成立：5分應該有足夠K棒"

    future_days = [d.strftime("%Y-%m-%d")
                   for d in pd.bdate_range(start="2026-12-17", periods=5)]
    archive(future_days, future_days)
    after = _run(monkeypatch, df_day)

    _assert_same(before, after, "封存檔加入未來分K")


def test_future_bars_in_every_timeframe_at_once(archive, monkeypatch):
    """日/週/60分/5分同時都多出未來K棒——最接近真實回放的情形
    （回測是在一份「已經長到今天」的完整資料上逐日往回跑）。"""
    archive(_trading_days(AS_OF, 60), _trading_days(AS_OF, 10))
    df_day = _daily(AS_OF, 400)
    before = _run(monkeypatch, df_day)

    future_days = [d.strftime("%Y-%m-%d")
                   for d in pd.bdate_range(start="2026-12-17", periods=5)]
    archive(future_days, future_days)
    extended = pd.concat([df_day, _daily_crash(df_day)], ignore_index=True)
    after = _run(monkeypatch, extended)

    _assert_same(before, after, "四個週期都加入未來K棒")


def test_future_bars_really_would_have_changed_the_conclusion(archive, monkeypatch):
    """正對照：上面三個測試如果只是因為合成資料太溫和而恆真，它們就什麼都
    沒驗證到。這裡把 as_of 推到未來K棒之後，確認那些K棒**真的**足以改變
    結論——也就是前面三個測試的「不變」確實是切片生效，不是資料沒差別。"""
    archive(_trading_days(AS_OF, 60), _trading_days(AS_OF, 10))
    df_day = _daily(AS_OF, 400)
    at_as_of = _run(monkeypatch, df_day)

    extended = pd.concat([df_day, _daily_crash(df_day)], ignore_index=True)
    later_as_of = str(extended["date"].iloc[-1])
    after_crash = _run(monkeypatch, extended, as_of=later_as_of)

    assert at_as_of["最終建議"] != after_crash["最終建議"], (
        "合成的未來K棒沒有改變結論，這組 fixture 太溫和、上面的測試會恆真。"
        f"兩邊都是：{at_as_of['最終建議']}"
    )


def test_as_of_on_a_holiday_falls_back_to_previous_trading_day(archive, monkeypatch):
    """as_of 落在非交易日時，資料日期要退回前一個交易日，而不是報錯或硬用
    as_of 當天（2026-12-19 是週六）。"""
    archive(_trading_days(AS_OF, 60), _trading_days(AS_OF, 10))
    df_day = _daily("2026-12-18", 400)

    result = _run(monkeypatch, df_day, as_of="2026-12-19")
    assert result["資料日期"][:10] == "2026-12-18"


def _zigzag(end: str, periods: int, base: float = 100.0,
             amp: float = 0.06, period: int = 18):
    """來回震盪的日線：製造出反覆測試同一價位帶的擺動高低點，讓
    _find_pivot_points()／整理平台偵測真的被觸發（見模組開頭護欄②）。"""
    idx = pd.bdate_range(end=end, periods=periods)
    t = np.arange(periods)
    px = np.round(base * (1 + amp * np.sin(2 * np.pi * t / period) + 0.0004 * t), 2)
    return pd.DataFrame({
        "date": [d.strftime("%Y-%m-%d") for d in idx],
        "open": px, "max": px * 1.012, "min": px * 0.988, "close": px,
        "volume": [1000.0 + (i % 7) * 300 for i in t],
    })


def _pattern_mentions(result: dict) -> list:
    keywords = ("平台", "型態", "頭", "收斂")
    out = []
    for detail in result["各週期明細"].values():
        for text in list(detail["理由"]) + list(detail["但書"]):
            if any(k in text for k in keywords):
                out.append(text)
    return out


def test_pattern_detection_is_immune_to_future_bars(archive, monkeypatch):
    """rolling(center=True) 的型態/平台偵測也不能被未來K棒影響。

    這是這支測試檔裡最該存在的一個案例：那個 center=True 是整份程式碼唯一
    往後看的地方。它只往**切片之內**的後方看，所以相對 as_of 並沒有未來
    資料——但那是推論，這裡要的是證據。
    """
    archive(_trading_days(AS_OF, 60), _trading_days(AS_OF, 10))

    df_day = _zigzag(AS_OF, 400)
    before = _run(monkeypatch, df_day)
    mentions = _pattern_mentions(before)
    assert mentions, (
        "這組資料沒有觸發任何平台/型態偵測，等於 rolling(center=True) 那條"
        "路徑沒被測到——_zigzag() 的震盪幅度或週期要調回會產生擺動高低點的值"
    )

    future_days = [d.strftime("%Y-%m-%d")
                   for d in pd.bdate_range(start="2026-12-17", periods=5)]
    archive(future_days, future_days)
    extended = pd.concat([df_day, _daily_crash(df_day)], ignore_index=True)
    after = _run(monkeypatch, extended)

    _assert_same(before, after, "型態偵測＋四週期都加入未來K棒")
    assert _pattern_mentions(after) == mentions


def test_precomputed_frames_then_slice_equals_fetching_only_up_to_as_of(archive, monkeypatch):
    """回測的快路徑必須跟 full_check 這條參考路徑算出**完全一樣**的結果。

    回測不能逐 as_of 重算指標（實測 run_all_indicators 在5分 11016 列上要
    436ms，47檔 x 180個as_of 要跑113分鐘），所以改成「每檔 load_frames 一次、
    逐日 evaluate_as_of」。那個做法的正當性全押在一個論證上：
    run_all_indicators 裡每個指標都只看過去（rolling/ewm/cumsum/shift），
    在完整序列上算一次再切片，等同只用那天為止的資料去算。

    這個測試就是把那個論證換成證據。它要是紅了，代表回測的每一個數字都不能
    信——而且是**不會有任何症狀**的那種錯，只會得到一份看起來很棒的報告。

    用 _zigzag 資料是為了讓平台/型態偵測真的被觸發（見模組開頭護欄②），
    不然只測到一堆單調均線。
    """
    all_days_60 = _trading_days("2026-12-23", 70)
    all_days_5 = _trading_days("2026-12-23", 15)
    archive(all_days_60, all_days_5)

    full = _zigzag("2026-12-23", 420)
    monkeypatch.setattr(mtc, "get_stock_data", lambda *a, **k: full.copy())

    # 快路徑：指標在「到回測結束日為止」的完整序列上算一次，之後只切片
    frames, overrides = mtc.load_frames(CODE, "TW", "token", "", "2024-01-01",
                                         as_of_date="2026-12-23")

    for as_of in ("2026-12-16", "2026-12-18", "2026-12-21"):
        fast = copy.deepcopy(mtc.evaluate_as_of(frames, as_of, "TW", overrides))
        reference = _run(monkeypatch, full, as_of=as_of)
        _assert_same(reference, fast, f"as_of={as_of} 的快路徑 vs 參考路徑")
        assert fast["週期資料狀態"]["5分"]["納入判讀"], "前提沒成立：這幾天應該四週期都齊"

    # 護欄：三個 as_of 算出來的結果不可以完全一樣，否則「兩條路徑相等」這件事
    # 是在一個不會變的東西上比對，等於沒比。
    snapshots = [str(copy.deepcopy(mtc.evaluate_as_of(frames, d, "TW", overrides)))
                 for d in ("2026-12-16", "2026-12-18", "2026-12-21")]
    assert len(set(snapshots)) > 1, (
        "三個 as_of 的結果一模一樣，這組 fixture 比不出東西——"
        "_zigzag 的震盪週期要調成在這幾天之間真的有變化")


def test_bars_as_of_never_includes_later_trading_days(archive):
    """封存檔切片這一層單獨驗一次：as_of 當天要含進來，之後的一根都不行。"""
    days = _trading_days(AS_OF, 10)
    archive(days, days)

    bars = iar.bars_as_of("60", CODE, AS_OF)
    assert not bars.empty
    assert bars["date"].astype(str).str[:10].max() == AS_OF, "as_of 當天的K棒應該要含進來"

    future_days = [d.strftime("%Y-%m-%d")
                   for d in pd.bdate_range(start="2026-12-17", periods=3)]
    archive(future_days, future_days)

    bars_again = iar.bars_as_of("60", CODE, AS_OF)
    assert bars_again["date"].astype(str).str[:10].max() == AS_OF, "未來的交易日漏進切片了"
    pd.testing.assert_frame_equal(bars, bars_again)

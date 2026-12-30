"""
📍關鍵價位穿越（key_level_cross.py + notify_email.py 新增區塊）的測試。

這個區塊是**純提示**：不參與計分、不改分類、不寫進 signal_log.csv／
signal_changes.csv。所以這裡測的是「有沒有正確抓到穿越、會不會重複通知、
資料不足會不會害整檔失敗、只有穿越事件時還會不會寄信」，不測買賣判讀。
"""

import json

import pandas as pd
import pytest

import key_level_cross as klc
import notify_email
from stock_core import calc_ma


# ------------------------------------------------------------------
# 造日K：先給一串收盤價，再用專案自己的 calc_ma() 算均線，不要在測試裡
# 手刻均線數字——手刻的話測的是「我算的平均」而不是程式用的那條均線。
# ------------------------------------------------------------------
def _frame(closes, highs=None, lows=None, periods=(20, 35, 60, 120, 240)):
    n = len(closes)
    df = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=n, freq="D").astype(str),
        "close": [float(c) for c in closes],
        "max": [float(h) for h in (highs if highs is not None else closes)],
        "min": [float(l) for l in (lows if lows is not None else closes)],
        "volume": [1000.0] * n,
    })
    return calc_ma(df, periods=periods)


def _flat_then(level, tail, bars=300, periods=(20, 35, 60, 120, 240), **kw):
    """前面一大段固定在 level（所有均線都收斂到 level），最後接上 tail。"""
    return _frame([level] * (bars - len(tail)) + list(tail), periods=periods, **kw)


# ------------------------------------------------------------------
# 1. 站上 / 跌破 / 剛好等於
# ------------------------------------------------------------------
def test_站上均線():
    # 前收 99 在均線之下、今收 101 在均線之上
    event = klc.detect(_flat_then(100.0, [99.0, 101.0]))
    assert event is not None
    assert event["kind"] == "站上"
    assert event["close"] == 101.0


def test_跌破均線():
    event = klc.detect(_flat_then(100.0, [101.0, 99.0]))
    assert event is not None
    assert event["kind"] == "跌破"
    assert event["close"] == 99.0


def _pinned_ma_frame(closes, ma=100.0):
    """把 MA35 釘死在 ma，用來精確測「剛好等於均線」的邊界。
    calc_ma() 算出來的均線幾乎不可能剛好是整數，硬湊測資只會讓測試在測
    「我自己算的平均」而不是邊界條件本身。"""
    df = _frame(closes, periods=(35,))
    df["MA35"] = ma
    return df


def test_今收剛好等於均線算站上():
    """今收 == 今日均線 → 條件是 close >= ma，算「站上」。"""
    event = klc.detect(_pinned_ma_frame([100.0] * 298 + [99.0, 100.0]))
    assert event is not None and event["kind"] == "站上", event
    assert event["level"] == 100.0


def test_前收剛好等於均線不算站上():
    """前收 == 前一日均線 → 前收不在均線「之下」，不是新的站上。"""
    assert klc.detect(_pinned_ma_frame([100.0] * 298 + [100.0, 101.0])) is None


def test_今收剛好等於均線不算跌破():
    """今收 == 今日均線 → close < ma 不成立，不是跌破。"""
    assert klc.detect(_pinned_ma_frame([100.0] * 298 + [101.0, 100.0])) is None


def test_連兩天都在線上不重複():
    """第一天站上會有事件，第二天還在線上就不該再報一次。"""
    crossed = _flat_then(100.0, [99.0, 101.0])
    assert klc.detect(crossed)["kind"] == "站上"
    # 再多一根同樣在線上的K棒：前收已經在均線之上，條件不成立
    still_above = _flat_then(100.0, [99.0, 101.0, 101.5])
    assert klc.detect(still_above) is None


# ------------------------------------------------------------------
# 2. 一次穿越多個價位 → 只留一行，而且是「最遠」那個
# ------------------------------------------------------------------
def test_一次跌破多條均線只留最遠的一個():
    """一根長黑同時跌破好幾條均線時只報一行，價位取離今收最遠的那一條，
    讓收盤價與價位的落差看得出這次跌破的幅度。

    刻意只算 20／60MA（不含生死線 35MA 與平台）——「35MA和平台優先」是更
    上位的規則，同一份測資裡混著會量不到「最遠」這條。"""
    closes = [80 + i * 0.2 for i in range(300)]      # 穩定上漲 → MA20 > MA60
    closes[-1] = closes[-2] - 25                      # 最後一根長黑，一次摜破兩條
    df = _frame(closes, periods=(20, 60))
    cur, prev = df.iloc[-1], df.iloc[-2]
    broken = [p for p in (20, 60)
              if prev["close"] >= prev[f"MA{p}"] and cur["close"] < cur[f"MA{p}"]]
    assert broken == [20, 60], f"測資前提：要一次跌破兩條，實際{broken}"

    event = klc.detect(df)
    assert event["kind"] == "跌破"
    furthest = max(float(cur[f"MA{p}"]) for p in broken)
    assert event["level"] == pytest.approx(furthest), \
        f"應取離今收最遠的價位 {furthest}，實際 {event['level']}"


def test_35MA優先於更遠的其他均線():
    """「同類中 35MA 和平台優先」排在「最遠」之前：同時跌破 20MA 與 35MA，
    即使 20MA 離今收更遠，報出來的仍然是生死線。"""
    closes = [80 + i * 0.2 for i in range(300)]
    closes[-1] = closes[-2] - 25
    df = _frame(closes, periods=(20, 35))
    cur, prev = df.iloc[-1], df.iloc[-2]
    assert cur["MA20"] > cur["MA35"], "測資前提：20MA 比 35MA 離今收更遠"
    assert all(prev["close"] >= prev[f"MA{p}"] and cur["close"] < cur[f"MA{p}"]
               for p in (20, 35)), "測資前提：兩條都被跌破"

    event = klc.detect(df)
    assert event["level_name"] == "日線35MA", event
    assert "生死線" in event["note"]


def test_同時有跌破和站上時跌破優先():
    """排序：跌破 → 壓力過不去 → 站上。人工塞一組事件驗排序，不依賴行情測資。"""
    rows = [
        {"kind": "站上", "level": 50.0, "level_name": "日線20MA", "close": 51.0},
        {"kind": "跌破", "level": 60.0, "level_name": "日線60MA", "close": 51.0},
        {"kind": "壓力過不去", "level": 55.0, "level_name": "左側平台", "close": 51.0},
    ]
    assert [r["kind"] for r in sorted(rows, key=klc.sort_key)] == \
        ["跌破", "壓力過不去", "站上"]


def test_同類中35MA和平台優先():
    rows = [
        {"kind": "跌破", "level": 61.0, "level_name": "日線60MA", "close": 50.0},
        {"kind": "跌破", "level": 55.0, "level_name": "日線35MA", "close": 50.0},
        {"kind": "跌破", "level": 52.0, "level_name": "左側平台", "close": 50.0},
    ]
    names = [r["level_name"] for r in sorted(rows, key=klc.sort_key)]
    assert names[-1] == "日線60MA", f"60MA 不該排在 35MA／平台前面：{names}"
    # 35MA 與平台同級，同級再比「離收盤最遠」
    assert names[0] == "日線35MA", names


# ------------------------------------------------------------------
# 3. 35MA 的生死線標記與均線方向
# ------------------------------------------------------------------
def test_35MA標生死線並附方向():
    """只算到 35MA（不給更長的均線），確保被選中的就是 35MA。"""
    closes = [100 - i * 0.1 for i in range(100)]   # 緩步下跌 → 均線下彎
    closes[-1] = closes[-2] + 5                     # 最後一根拉上去站上均線
    df = _frame(closes, periods=(20, 35))
    event = klc.detect(df)
    assert event is not None
    assert event["level_name"] == "日線35MA", event
    assert "生死線" in event["note"]
    assert any(d in event["note"] for d in ("上揚", "走平", "下彎")), event["note"]


def test_非35MA不標生死線():
    closes = [100 - i * 0.1 for i in range(300)]
    closes[-1] = closes[-2] + 20    # 一次站上好幾條
    df = _frame(closes, periods=(20, 60, 120))   # 刻意不算 35MA
    event = klc.detect(df)
    assert event["kind"] == "站上"
    assert event["level_name"] != "日線35MA", "測資前提：這次選中的不是35MA"
    assert "生死線" not in event["note"]


# ------------------------------------------------------------------
# 4. 左側平台：重用 sop_decision 的候選，且不被今天的K棒改動
# ------------------------------------------------------------------
def _platform_frame(tail):
    """造一段反覆測試同一個價位的左側平台（高點都在 110 附近），再接上 tail。"""
    closes, highs, lows = [], [], []
    for _ in range(12):                       # 12 個來回 → 多次觸碰 110
        closes += [104, 106, 109, 106, 104]
        highs += [105, 107, 110, 107, 105]
        lows += [103, 105, 108, 105, 103]
    closes += list(tail)
    highs += list(tail)
    lows += list(tail)
    return _frame(closes, highs=highs, lows=lows, periods=(20, 35))


def test_平台價位只用前一根K棒以前的資料算():
    """同一份左側歷史，接上不同的今日K棒，平台候選價位必須一模一樣。"""
    base = _platform_frame([100.0, 101.0])
    spiked = _platform_frame([100.0, 180.0])   # 今天爆衝，不可以改掉平台價位
    assert klc._platform_levels(base) == klc._platform_levels(spiked)


def test_站上左側平台():
    levels = klc._platform_levels(_platform_frame([100.0, 101.0]))
    assert levels, "測資前提：要抓得到左側平台價位"
    target = max(levels)
    # 前收在平台之下、今收站上去
    event = klc.detect(_platform_frame([target - 2, target + 1]))
    assert event is not None
    assert event["kind"] == "站上"
    assert event["level_name"] == klc.PLATFORM_NAME, event
    assert event["level"] == pytest.approx(target)


def test_前收今收同側不算穿越():
    levels = klc._platform_levels(_platform_frame([100.0, 101.0]))
    target = max(levels)
    # 兩根都在平台之下 → 平台這項沒有事件
    event = klc.detect(_platform_frame([target - 3, target - 2]))
    assert event is None or event["level_name"] != klc.PLATFORM_NAME


# ------------------------------------------------------------------
# 5. 壓力過不去
# ------------------------------------------------------------------
def test_壓力過不去():
    """今高摸到壓力（>= 壓力×0.995）但今收收不上去（< 壓力×0.985）。"""
    closes = [100.0] * 298 + [90.0, 97.5]
    highs = list(closes)
    highs[-1] = 100.0            # 今高摸到上方那道壓力
    df = _frame(closes, highs=highs, periods=(20, 35))
    resistance = float(df.iloc[-1]["MA35"])
    assert df.iloc[-1]["close"] < resistance, "測資前提：今收仍在壓力之下"

    event = klc.detect(df)
    assert event is not None
    assert event["kind"] == "壓力過不去", event
    assert event["level"] == pytest.approx(resistance)
    assert event["high"] == 100.0


def test_摸到壓力但收很近不算過不去():
    """今收 >= 壓力×0.985 → 還沒到「明顯收不上去」的程度，不報。"""
    closes = [100.0] * 298 + [90.0, 98.8]
    highs = list(closes)
    highs[-1] = 100.0
    df = _frame(closes, highs=highs, periods=(20, 35))
    event = klc.detect(df)
    assert event is None or event["kind"] != "壓力過不去", event


def test_沒摸到壓力不算過不去():
    closes = [100.0] * 298 + [90.0, 95.0]
    highs = list(closes)
    highs[-1] = 96.0             # 離 100 還很遠
    df = _frame(closes, highs=highs, periods=(20, 35))
    event = klc.detect(df)
    assert event is None or event["kind"] != "壓力過不去", event


def test_門檻來自sop_rules而不是寫死():
    from sop_decision import RULES
    cfg = RULES["key_level_cross"]
    assert cfg["resistance_touch_pct"] == 0.995
    assert cfg["resistance_fail_pct"] == 0.985


# ------------------------------------------------------------------
# 6. 下一關
# ------------------------------------------------------------------
def test_下一關取同方向最近的價位():
    closes = [100 - i * 0.1 for i in range(300)]
    closes[-1] = closes[-2] + 20
    df = _frame(closes)
    event = klc.detect(df)
    assert event["kind"] == "站上"
    if event["next_level"] is not None:
        assert event["next_level"] > event["close"], event


def test_沒有下一關就是None():
    """所有均線都收斂在同一個價位，站上之後上方沒有別的價位了。"""
    event = klc.detect(_flat_then(100.0, [99.0, 101.0], periods=(35,)))
    assert event["kind"] == "站上"
    assert event["next_level"] is None, event


# ------------------------------------------------------------------
# 7. 資料不足：略過該條／該項，不可以讓整檔失敗
# ------------------------------------------------------------------
@pytest.mark.parametrize("df", [
    None,
    pd.DataFrame(),
    pd.DataFrame({"x": [1]}),                       # 完全不相干的欄位
    pd.DataFrame({"close": [100.0]}),               # 只有一根K棒
    pd.DataFrame({"close": [100.0, float("nan")]}),  # 今收是 NaN
])
def test_資料不足回None不丟例外(df):
    assert klc.detect(df) is None


def test_長均線暖身不足仍然看得到短均線():
    """只有 40 根K棒：MA120／MA240 全是 NaN，MA20／MA35 照常判斷。"""
    df = _frame([100.0] * 38 + [99.0, 101.0])
    assert df.iloc[-1]["MA120"] != df.iloc[-1]["MA120"], "測資前提：MA120 是 NaN"
    event = klc.detect(df)
    assert event is not None and event["kind"] == "站上"
    assert event["level_name"] in ("日線20MA", "日線35MA"), event


def test_左側資料不足時平台略過但均線照算():
    df = _frame([100.0] * 23 + [99.0, 101.0])
    assert klc._platform_levels(df) == []
    assert klc.detect(df)["kind"] == "站上"


# ------------------------------------------------------------------
# 8. 顯示格式（notify_email 那層）
# ------------------------------------------------------------------
@pytest.mark.parametrize("value, expected", [
    (98.5, "98.5"), (120.0, "120.0"), (117.5, "117.5"),
    (51.3, "51.3"), (100.25, "100.25"), (9.05, "9.05"),
])
def test_價位顯示格式(value, expected):
    assert notify_email._price_text(value) == expected


def test_純文字格式與範例一致():
    rows = [
        {"name": "範例甲", "code": "0001", "kind": "跌破", "level": 100.2,
         "level_name": "日線35MA", "note": "生死線，下彎", "close": 98.5,
         "next_level": 95.0, "source": "固定"},
        {"name": "範例乙", "code": "0002", "kind": "壓力過不去", "level": 120.0,
         "level_name": "左側平台", "note": "", "close": 117.5, "high": 119.8,
         "next_level": None, "source": "固定"},
        {"name": "範例丙", "code": "0003", "kind": "站上", "level": 51.3,
         "level_name": "日線120MA", "note": "走平", "close": 52.0,
         "next_level": 55.0, "source": "固定"},
    ]
    assert notify_email._key_level_to_plain(rows) == [
        "📉 範例甲（0001）收 98.5，跌破日線35MA 100.2（生死線，下彎）｜下一關 95.0",
        "🚧 範例乙（0002）最高 119.8，壓力 120.0 過不去，收 117.5",
        "📈 範例丙（0003）收 52.0，站上日線120MA 51.3（走平）｜下一關 55.0",
    ]


def test_html版也有同樣的內容():
    rows = [{"name": "範例甲", "code": "0001", "kind": "跌破", "level": 100.2,
             "level_name": "日線35MA", "note": "生死線，下彎", "close": 98.5,
             "next_level": 95.0, "source": "固定"}]
    html = notify_email._key_level_to_html(rows)
    for fragment in ["範例甲", "0001", "跌破日線35MA 100.2", "生死線，下彎", "下一關 95.0"]:
        assert fragment in html, f"HTML 版缺少 {fragment}：\n{html}"


def test_區塊標題註明非買賣結論():
    title = notify_email.KEY_LEVEL_SECTION_TITLE
    assert "價位提示" in title and "SOP" in title, title


# ------------------------------------------------------------------
# 9. 整條 main()：同一資料日重跑不重複、只有穿越事件也會寄信
# ------------------------------------------------------------------
_EVENT = {"kind": "跌破", "level": 100.2, "level_name": "日線35MA",
          "note": "生死線，下彎", "close": 98.5, "next_level": 95.0}


def _run_main(monkeypatch, tmp_path, *, data_date="2026-12-29", logged_date="2026-12-24",
              bucket="觀望", prev="觀望", key_event=_EVENT):
    """只換掉外部依賴（API／寄信／檔案路徑），main() 本身照跑。
    預設 bucket == prev → 沒有任何分類異動，只剩關鍵價位這個觸發來源。"""
    monkeypatch.setenv("GMAIL_ADDRESS", "test@example.com")
    monkeypatch.setenv("GMAIL_APP_PASSWORD", "dummy")
    monkeypatch.setenv("FINMIND_TOKEN", "")
    monkeypatch.setenv("FUGLE_API_KEY", "dummy")

    state_file = tmp_path / "last_signals.json"
    state_file.write_text(json.dumps({"2330_TW": {
        "名稱": "台積電", "代碼": "2330", "長期": prev, "試單": False,
        "來源": "固定", "大戶": None}}, ensure_ascii=False), encoding="utf-8")
    log_file = tmp_path / "signal_log.csv"
    log_file.write_text(
        "date,name,code,market,horizon,close,signal\n"
        f"{logged_date},台積電,2330,TW,長期,100.0,{prev}\n", encoding="utf-8")

    monkeypatch.setattr(notify_email, "STATE_FILE", state_file)
    monkeypatch.setattr(notify_email, "SIGNAL_LOG_FILE", log_file)
    monkeypatch.setattr(notify_email, "SIGNAL_CHANGES_FILE", tmp_path / "signal_changes.csv")
    monkeypatch.setattr(notify_email, "full_watchlist",
                        lambda: [("台積電", "2330", "TW", "固定")])
    monkeypatch.setattr(notify_email, "_check_long",
                        lambda code, market, token, key: (
                            bucket, 98.5, data_date, False, [], False, key_event, None))
    monkeypatch.setattr(notify_email, "_check_holding", lambda *a: None)
    monkeypatch.setattr(notify_email, "_check_contract_liability", lambda *a: None)
    monkeypatch.setattr(notify_email, "_load_my_holdings", lambda: {})
    monkeypatch.setattr(notify_email.ir, "archive_tpex_snapshot", lambda d: "")
    monkeypatch.setattr(notify_email.iar, "flush", lambda: {})
    monkeypatch.setattr(notify_email.src_conflicts, "append_conflicts", lambda rows: 0)

    sent = []
    monkeypatch.setattr(notify_email, "send_email",
                        lambda subject, plain, html, addr, pwd: sent.append((plain, html)))
    notify_email.main()
    return sent


def test_只有穿越事件也會寄信(monkeypatch, tmp_path):
    """分類沒變、沒有大戶異動、沒有停損——以前這種日子會「不寄信」。"""
    sent = _run_main(monkeypatch, tmp_path)
    assert len(sent) == 1, "有穿越事件就該寄信"
    plain, html = sent[0]
    assert "關鍵價位穿越" in plain and "跌破日線35MA 100.2" in plain
    assert "關鍵價位穿越" in html


def test_同一資料日重跑不重複通知(monkeypatch, tmp_path):
    """休市或備援排程重跑會抓到同一根日K；資料日期跟 signal_log 上一筆相同
    就不該再提示一次（也就不該為了它寄信）。"""
    sent = _run_main(monkeypatch, tmp_path, data_date="2026-12-24", logged_date="2026-12-24")
    assert sent == [], "同一個資料日不該重複通知"


def test_沒有穿越事件時維持原本的不寄信(monkeypatch, tmp_path):
    sent = _run_main(monkeypatch, tmp_path, key_event=None)
    assert sent == []


def test_stdout只印筆數不印價位(monkeypatch, tmp_path, capsys):
    """這個 repo 是公開的，GitHub Actions 的 run log 任何人都看得到。"""
    _run_main(monkeypatch, tmp_path)
    out = capsys.readouterr().out
    assert "關鍵價位1筆" in out, out
    for forbidden in ["98.5", "100.2", "台積電", "2330", "生死線"]:
        assert forbidden not in out, f"stdout 不該出現 {forbidden!r}：\n{out}"


def test_不動既有紀錄檔的欄位與分類(monkeypatch, tmp_path):
    """關鍵價位提示不可以寫進 signal_log.csv／signal_changes.csv。"""
    _run_main(monkeypatch, tmp_path)
    log = (tmp_path / "signal_log.csv").read_text(encoding="utf-8").splitlines()
    assert log[0] == "date,name,code,market,horizon,close,signal"
    for line in log[1:]:
        assert line.split(",")[-1] in ("觀望", "買進", "加碼", "賣出減碼"), line
    assert not (tmp_path / "signal_changes.csv").exists(), \
        "分類沒變，不該寫 signal_changes.csv"

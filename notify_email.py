"""
每天排程執行一次，判讀「長期（週+日）」SOP結論，只要「跟上次不一樣」就
寄一封 Email 通知，內容分成 📅長線留倉異動／🏦大戶持股動向 兩個區塊
（都是「有變化才通知」）；另外會附上📍關鍵價位穿越（涵蓋整份清單，只要
今天穿過關鍵均線或左側平台就列一行，純價位提示、不是買賣結論，見
key_level_cross.py——有穿越事件就算沒有任何分類異動也會寄信）；台灣時間
每週一會多附上📈合約負債上升中
清單，這個不是「異動通知」，是刻意每週固定提醒目前哪些股票合約負債正在
上升，讓使用者維持印象（見_is_monday_in_taiwan()、contract_liability.py）。

被 .github/workflows/notify.yml 排程呼叫，不是給 Streamlit 用的。

需要的環境變數（GitHub Actions Secrets）：
    FINMIND_TOKEN       FinMind API Token（沒有也能跑，用免費額度）
    FUGLE_API_KEY        Fugle 行情 API Key（沒有的話，長期判讀仍會跑，只是
                         不會做60分/5分同步確認，見下方2026-10-20說明）
    GMAIL_ADDRESS        寄件/收件用的 Gmail 帳號
    GMAIL_APP_PASSWORD   Gmail「應用程式密碼」（16碼），不是登入密碼

狀態檔：data/last_signals.json，記錄上一次每檔股票的「長期」分類，
本次執行後會覆寫最新結果並由 workflow 自動 commit 回 repo。

2026-09-15：GitHub 的 schedule cron 沒有 SLA，偶爾會延遲或整次漏跳
（曾發生排定時間過了一小時以上都沒觸發），所以 notify.yml 現在在原本
時間點之外多排了兩個備援時間點。為了避免同一天被觸發兩三次就重複判讀、
重複寄信，main() 一開始會先檢查 signal_log.csv 今天是不是已經跑過，
跑過就直接跳過（見 _already_ran_today()）。

2026-10-20：「短期（60分+5分）」的異動通知與盤中複查（原
notify_intraday.py）已移除——實際上沒有在依60分/5分做短線進出場，通知
純屬噪音，且盤中複查白白消耗Fugle API額度。⚡短線進場的判讀邏輯本身
還留在sop_decision.py，「短線進場」頁(pages/1_短線進場.py)想手動查還是
能查，只是不再自動通知、不再有獨立的盤中排程。

2026-10-20（同日）：陽明(2609)案例發現，_check_long()原本呼叫full_check()
時故意把fugle_api_key傳空字串，等於「長期」判讀完全不看60分/5分，連
sop_decision.py裡現成的combine_timeframes_ambiguous_guard（任一週期沒
同步翻多就強制觀望、不准輸出模糊加碼）都沒機會接管。現在改成真的把
fugle_api_key傳進full_check()，讓週/日/60分/5分一起丟進同一次
combine_timeframes()——這不是把上面拿掉的⚡短線進場異動通知裝回來
（短線本身不會再單獨寄信/單獨記錄），純粹是讓「長期」這個結論在判斷
加碼/買進時，多一層「60分/5分有沒有同步」的否決層。代價：又需要
Fugle Key、又會對60分/5分發API請求（量級跟拿掉前的短線檢查差不多），
沒設定FUGLE_API_KEY時full_check()會自動略過60分/5分，長期判讀照跑
（跟以前一樣只看週+日），不會整個失敗。
"""

import concurrent.futures
import csv
import json
import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

import institutional_ranking as ir
import intraday_archive as iar
import key_level_cross as klc
import sop_rule_conflicts as src_conflicts
import jason_stock_mentions as jsm
import youtube_stock_mentions as ytm
from contract_liability import compute_latest_change, fetch_contract_liability_trend
from holding_shares import compute_consecutive_signals, fetch_major_holder_trend
from multi_timeframe_check import full_check
from sop_decision import RULES, TRIAL_EXIT_CONDITIONS, classify_final
from tw_time import taiwan_now, taiwan_today
from stock_core import unique_watchlist

STATE_FILE = Path(__file__).parent / "data" / "last_signals.json"
SIGNAL_LOG_FILE = Path(__file__).parent / "data" / "signal_log.csv"
SIGNAL_CHANGES_FILE = Path(__file__).parent / "data" / "signal_changes.csv"

# 跟網站同一套配色：台股慣例紅漲綠跌（買進/加碼=紅、賣出減碼=綠）
BUCKET_ORDER = {"加碼": 0, "買進": 1, "觀望": 2, "賣出減碼": 3}
BUCKET_STYLE = {
    "加碼":     {"color": "#e53935", "bg": "#fdecea", "icon": "🔺🔺"},
    "買進":     {"color": "#e53935", "bg": "#fdecea", "icon": "🔺"},
    "觀望":     {"color": "#757575", "bg": "#f5f5f5", "icon": "⚪"},
    "賣出減碼": {"color": "#43a047", "bg": "#eaf6ec", "icon": "🔻"},
}

HORIZON_LABEL = {"長期": "📅 長線留倉"}

# 大股東(>400張)持股比例，觸發通知的兩種條件（任一成立就寄）：
# 1. 連續N週同方向（跟網頁圖表 pages/3_多週期整合分析.py 用同一個預設N=3）
# 2. 單週漲跌幅度達門檻（即使前面方向不一致、湊不滿連續N週，單週劇變
#    也可能是重要訊號，例如友達2026-09-24那週單週+5.8個百分點）
HOLDING_CONSECUTIVE_N = 3
HOLDING_JUMP_THRESHOLD = 2.0  # 百分點

# 合約負債（先收款）是季更新的財報科目，不像股價/大戶持股天天或每週都有
# 新資料，天天查FinMind只會白白浪費額度、查到一樣的結果。只在台灣時間
# 週一查一次（跟TDCC股權分散表同一天更新），而且不是「有變化才通知」，
# 是刻意「每週都列一次目前正在上升的股票」，用來維持印象，同一批股票
# 連續好幾週出現是預期行為，不是重複通知的bug。


def _is_monday_in_taiwan() -> bool:
    """是否為台灣時間的週一，用共用的tw_time.taiwan_today()判斷（見
    tw_time.py說明：GitHub Actions runner是UTC時間，不能直接用
    date.today()/weekday()判斷台灣本地的星期幾）。"""
    return taiwan_today().weekday() == 0

HOLDING_STYLE = {
    "上升": {"color": "#e53935", "bg": "#fdecea", "icon": "🔺"},
    "下降": {"color": "#43a047", "bg": "#eaf6ec", "icon": "🔻"},
}

# 真實持股停損提醒：data/my_holdings.csv記錄的個人成本價/股數，不是但丁
# 老師SOP方法論的一部分（SOP只判讀股票本身技術結構，不知道你的成本），
# 刻意跟sop_rules.yaml分開存放、寫死在這裡。門檻-15%：現有SOP的「賣出
# 減碼」本身就是結構性停損，這條只是抓SOP沒抓到的漏網情況，門檻故意
# 設寬一點避免跟台股正常波動（比歐美股更大）搶著觸發。
MY_HOLDINGS_FILE = Path(__file__).parent / "data" / "my_holdings.csv"
STOP_LOSS_THRESHOLD = -0.15


def full_watchlist():
    """
    固定清單 + 三份每週輪替名單（法人排行／雷老闆YT提及／Jason提及）的
    聯集，一起餵給每天的判讀。回傳 [(name, code, market, source), ...]。
    三份輪替名單是各自獨立算的（互相不知道彼此選了誰），同一檔如果被
    不只一個輪替來源同時選到，不會像以前那樣「先來的算、後面的直接
    丟掉」，而是把來源合併顯示，例如"🔥法人排行(買超)＋Jason提及"——
    多個獨立來源同時關注同一檔，本身就是比單一來源更值得注意的訊號，
    用🔥標出來，不要讓這個資訊被去重邏輯默默吃掉。已經在固定清單（核心
    持股）裡的代碼不會再被輪替名單標記（核心持股不需要這種「被關注」
    提示）。三份輪替名單都是每週一由 .github/workflows/
    weekly_institutional_rotation.yml 重新計算、覆寫 data/ 底下對應的
    json檔（見 institutional_ranking.py、youtube_stock_mentions.py、
    jason_stock_mentions.py），這裡只負責讀取、合併、去重。
    """
    result = [(name, code, market, "固定") for name, code, market in unique_watchlist()]
    fixed_codes = {code for _, code, _market, _source in result}

    rotating: Dict[str, dict] = {}

    def _merge(name, code, market, label):
        if code in fixed_codes:
            return
        entry = rotating.setdefault(code, {"name": name, "market": market, "sources": []})
        entry["sources"].append(label)

    for name, code, market, side in ir.rotating_watchlist():
        _merge(name, code, market, f"法人排行({side})")
    for name, code, market, source in ytm.rotating_watchlist():
        _merge(name, code, market, source)
    for name, code, market, source in jsm.rotating_watchlist():
        _merge(name, code, market, source)

    for code, info in rotating.items():
        label = "＋".join(info["sources"])
        if len(info["sources"]) >= 2:
            label = f"🔥{label}"
        result.append((info["name"], code, info["market"], label))
    return result


def _already_ran_today(today: str) -> bool:
    """
    檢查 signal_log.csv 最後一行的日期是不是就是今天。同一天的多次執行
    一定是「原排程 + 備援排程」重複觸發（同一天不會有兩個不同日期交錯），
    所以只看最後一行就夠，不用整份掃描。
    """
    if not SIGNAL_LOG_FILE.exists():
        return False
    with open(SIGNAL_LOG_FILE, "rb") as f:
        try:
            f.seek(-2, os.SEEK_END)
            while f.read(1) != b"\n":
                f.seek(-2, os.SEEK_CUR)
        except OSError:
            f.seek(0)  # 檔案不到2個byte（理論上不會發生，防呆）
        last_line = f.readline().decode("utf-8", errors="ignore").strip()
    if not last_line or last_line.startswith("date,"):
        return False
    return last_line.split(",", 1)[0] == today


def load_last_state() -> dict:
    if not STATE_FILE.exists():
        return {}
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_state(state: dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(
        json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _load_last_logged() -> Dict[tuple, tuple]:
    """signal_log.csv 每檔最後一筆長期紀錄：{(code, market): (date, close)}。
    要在 append_signal_log() 寫入本次結果之前呼叫，拿到的才是「上一筆」。"""
    if not SIGNAL_LOG_FILE.exists():
        return {}
    with open(SIGNAL_LOG_FILE, "r", newline="", encoding="utf-8") as f:
        return {(r["code"], r["market"]): (r["date"], r["close"])
                for r in csv.DictReader(f) if r["horizon"] == "長期"}


def append_signal_log(today: str, rows: list) -> None:
    """
    每天執行都會呼叫（不管有沒有寄信），把每檔股票當天的收盤價、SOP
    結論、判讀屬於「長期」或「短期」都記一筆，方便之後回頭做正式回測。

    row 可以帶自己的 "date"（長期用的是日K實際收盤日期，見
    multi_timeframe_check.full_check() 回傳的「資料日期」），沒帶就用
    today（短期沿用原本行為，一律用呼叫當下的系統日期）。寫入前會先
    讀現有檔案，同一個 (code, horizon, date, signal, close) 如果已經
    一模一樣記錄過就跳過不重複寫——這是為了避免盤前提早跑、假日手動
    重跑（workflow_dispatch）等情況抓到同一根日K、判讀結果完全相同，
    卻被記成兩個不同的「日子」，讓之後拿這份log做回測時被假的重複快照
    誤導。注意這裡連 signal/close 也一起比對，不是只比對日期：短期一天
    內本來就可能因為盤中複查記錄到好幾筆「同一天、不同訊號」的真實變化
    （見 notify_intraday.py），這種不能被當成重複而濾掉，只有內容也完全
    相同時才視為真正的重複快照。
    """
    SIGNAL_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    file_exists = SIGNAL_LOG_FILE.exists()

    already_logged = set()
    if file_exists:
        with open(SIGNAL_LOG_FILE, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                already_logged.add((row["code"], row["horizon"], row["date"],
                                     row["signal"], row["close"]))

    new_rows = []
    for r in rows:
        row_date = r.get("date") or today
        key = (r["code"], r["horizon"], row_date, r["signal"], str(r["close"]))
        if key in already_logged:
            continue
        already_logged.add(key)
        new_rows.append((row_date, r))

    if not new_rows:
        return

    with open(SIGNAL_LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["date", "name", "code", "market", "horizon", "close", "signal"])
        for row_date, r in new_rows:
            writer.writerow([row_date, r["name"], r["code"], r["market"],
                              r["horizon"], r["close"], r["signal"]])


def append_signal_changes(changes: list, horizon: str) -> None:
    """
    事件式紀錄：只在訊號「真的改變」時才寫一筆，跟 signal_log.csv 那種
    「不管有沒有變化、每次執行都記一筆快照」不同。目的是之後要做「照
    訊號進出場」的模擬回測時，可以直接照這份事件序列組出每一段「進場
    時間+價格 → 出場時間+價格」的持有區間，不用再從snapshot log自己
    猜訊號到底是哪個時間點變的（尤其短期一天可能複查很多次）。
    changes 的每個元素預期帶 name/code/source/prev/new/close。
    """
    if not changes:
        return
    SIGNAL_CHANGES_FILE.parent.mkdir(parents=True, exist_ok=True)
    file_exists = SIGNAL_CHANGES_FILE.exists()
    now = taiwan_now().isoformat(timespec="seconds")
    with open(SIGNAL_CHANGES_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "name", "code", "market", "horizon",
                              "prev_signal", "new_signal", "close", "source"])
        for c in changes:
            writer.writerow([now, c["name"], c["code"], c.get("market", "TW"), horizon,
                              c["prev"], c["new"], c.get("close"), c.get("source", "固定")])


def send_email(subject: str, plain_body: str, html_body: str,
                gmail_address: str, app_password: str) -> None:
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = gmail_address
    msg["To"] = gmail_address
    msg.attach(MIMEText(plain_body, "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))
    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(gmail_address, app_password)
        server.sendmail(gmail_address, [gmail_address], msg.as_string())


def _html_wrap(title: str, subtitle: str, body_html: str) -> str:
    return f"""\
<html><head><meta charset="utf-8"></head><body style="margin:0; padding:0; background:#f0f2f5;">
<div style="max-width:520px; margin:0 auto; padding:24px 16px;
            font-family:-apple-system,'PingFang TC','Microsoft JhengHei',Arial,sans-serif;">
  <h2 style="margin:0 0 4px; color:#222; font-size:20px;">📊 {title}</h2>
  <p style="margin:0 0 20px; color:#888; font-size:13px;">{subtitle}</p>
  {body_html}
  <p style="margin-top:24px; color:#aaa; font-size:11px; line-height:1.6;">
    僅供輔助判讀，不構成投資建議。📅長線留倉依「週+日+60分+5分」整合結論，
    其中60分/5分是<b>執行當時的盤中狀態</b>——同一根日K在盤中不同時刻跑可能
    得到不同結論，請對照標頭的資料基準與執行時刻。
    🏦大戶持股依TDCC集保週資料（僅台股個股/ETF），連續{HOLDING_CONSECUTIVE_N}週同向
    或單週變動達{HOLDING_JUMP_THRESHOLD:g}個百分點才提示。
    📈合約負債依FinMind季報資料（僅台股個股/ETF），每週一固定列出目前
    「最新一季比上一季上升」的股票，同一批可能連續好幾週出現，用來維持
    印象，不是異動通知。
    📍關鍵價位穿越只比較日K最後兩根已收完的K棒，涵蓋整份清單，是<b>價位提示</b>
    不是買賣結論——它不參與任何計分、不影響上面的分類，以SOP結論為準。
  </p>
</div>
</body></html>"""


def _card_html(icon: str, color: str, bg: str, title_line: str, detail_line: str = "") -> str:
    detail = f'<div style="margin-top:2px; color:#555; font-size:13px;">{detail_line}</div>' if detail_line else ""
    return f"""\
  <div style="border-left:4px solid {color}; background:{bg}; border-radius:4px;
              padding:12px 14px; margin-bottom:10px;">
    <div style="font-size:15px; color:#222;">
      <span style="font-size:17px;">{icon}</span>
      <b>{title_line}</b>
    </div>
    {detail}
  </div>
"""


def _section_html(title: str, cards_html: str) -> str:
    if not cards_html:
        return ""
    return f'<h3 style="margin:20px 0 8px; color:#444; font-size:15px;">{title}</h3>{cards_html}'


def _bucket_label(bucket: str, trial: bool) -> str:
    """分類的顯示文字。只給信件用，存檔（state／signal_log／signal_changes）
    一律存四類原文。"""
    if not trial:
        return bucket
    return f"{bucket}（試單 {RULES['entry_rules']['sizing']['trial_pct']['value']:.0%}）"


def _trial_exit_text() -> str:
    conditions = " ".join(f"{n}{c}" for n, c in zip("①②③", TRIAL_EXIT_CONDITIONS))
    return f"🔰 左側試單，不是波段買進。任一成立就先出場（本週期＝日線）：{conditions}"


def _trial_exit_html() -> str:
    return f'<div style="color:#b26a00; font-size:12px; margin-top:4px;">{_trial_exit_text()}</div>'


RULE_CHANGE_NOTE = "⚙️ 規則更新造成，非行情變化"
TRIAL_UPGRADE_NOTE = "🔰 試單轉為波段買進"
TRIAL_DOWNGRADE_NOTE = "⚠️ 波段買進轉弱為試單：股價已在下彎的生死線之下"


def _trial_switch_note(c: dict) -> str:
    """分類前後都是「買進」、只有試單與否改變時的說明；其他異動回傳空字串。"""
    if c["prev"] != c["new"]:
        return ""
    return TRIAL_DOWNGRADE_NOTE if c.get("trial") else TRIAL_UPGRADE_NOTE


def build_first_run_email(today: str, new_state: dict, basis: str) -> tuple:
    rows = sorted(
        new_state.values(),
        key=lambda v: BUCKET_ORDER.get(v.get("長期"), 9),
    )

    plain_lines = [f"但丁股票SOP 通知已啟用（{today}）", basis, "", "今天的起始分類（長期）：", ""]
    for v in rows:
        badge = _source_badge(v.get("來源"))
        plain_lines.append(f"・{badge}{v['名稱']}（{v['代碼']}）：長期={_bucket_label(v['長期'], v.get('試單'))}")
        if v.get("試單"):
            plain_lines.append(f"　　{_trial_exit_text()}")
    plain_lines += ["", "之後只有分類「變化」時才會再寄信通知你。", "🔄 標記代表這是本週法人買賣超排行自動加入的股票。"]
    plain = "\n".join(plain_lines)

    cards = ""
    for v in rows:
        style = BUCKET_STYLE[v["長期"]]
        badge = _source_badge(v.get("來源"))
        cards += _card_html(
            style["icon"], style["color"], style["bg"],
            f"{badge}{v['名稱']}（{v['代碼']}）",
            f'長期：<span style="color:{style["color"]}; font-weight:600;">'
            f'{_bucket_label(v["長期"], v.get("試單"))}</span>'
            f'{_trial_exit_html() if v.get("試單") else ""}',
        )
    html_body = cards + (
        '<p style="color:#888; font-size:13px; margin-top:16px;">'
        "之後只有分類「變化」時才會再寄信通知你。</p>"
    )
    html = _html_wrap("但丁股票SOP 通知已啟用", f"{today}｜{basis}", html_body)
    return plain, html


def _data_basis(log_rows: list) -> str:
    """
    這封信的「資料基準」：日K最後一根的實際交易日 + 本次執行的台灣時刻。

    2026-12-01：診斷「信的結論跟問 chat 得到的不一致」時發現，長期分類
    其實是 (日K, 執行當下的60分/5分) 的函數——同一根日K、同一個收盤價，
    在盤中不同時刻跑會得到相反結論（實例：signal_log.csv 裡
    2026-10-22 中鋼2002 同為 19.55 卻記到「觀望」與「買進」各一筆）。
    信上只寫執行日期的話，無法分辨看到的是哪個瞬間的快照，所以這裡把
    交易日與執行時刻都標出來。多檔股票的交易日不一致時（個股停牌、剛
    上市資料不足）顯示成區間。
    """
    dates = sorted({r["date"] for r in log_rows if r.get("date")})
    if not dates:
        span = "無資料"
    elif len(dates) == 1:
        span = dates[0]
    else:
        span = f"{dates[0]}~{dates[-1]}"
    return f"資料基準 {span}｜執行 {taiwan_now():%Y-%m-%d %H:%M}(台灣)"


def _source_badge(source: str) -> str:
    return "🔄 " if source and source != "固定" else ""


def _changes_to_plain(changes: list) -> list:
    lines = []
    for c in changes:
        style = BUCKET_STYLE[c["new"]]
        badge = _source_badge(c.get("source"))
        suffix = f"　[{c['source']}]" if badge else ""
        breakout_suffix = "　📐帶量突破確認" if c.get("breakout") else ""
        lines.append(
            f"{style['icon']} {badge}{c['name']}（{c['code']}）："
            f"{_bucket_label(c['prev'], c.get('prev_trial'))} → {_bucket_label(c['new'], c.get('trial'))}"
            f"{suffix}{breakout_suffix}"
        )
        if _trial_switch_note(c):
            lines.append(f"　　{_trial_switch_note(c)}")
        if c.get("rule_change"):
            lines.append(f"　　{RULE_CHANGE_NOTE}")
        if c.get("trial"):
            lines.append(f"　　{_trial_exit_text()}")
    return lines


def _changes_to_html(changes: list) -> str:
    cards = ""
    for c in changes:
        style = BUCKET_STYLE[c["new"]]
        badge = _source_badge(c.get("source"))
        source_html = (
            f'<div style="color:#999; font-size:11px; margin-top:2px;">🔄 {c["source"]}</div>'
            if badge else ""
        )
        breakout_html = (
            '<div style="color:#5c6bc0; font-size:12px; margin-top:2px;">📐 帶量突破確認</div>'
            if c.get("breakout") else ""
        )
        rule_change_html = (
            f'<div style="color:#777; font-size:12px; margin-top:2px;">{RULE_CHANGE_NOTE}</div>'
            if c.get("rule_change") else ""
        )
        trial_html = _trial_exit_html() if c.get("trial") else ""
        if _trial_switch_note(c):
            trial_html = (f'<div style="color:#b26a00; font-size:12px; margin-top:4px;">'
                          f'{_trial_switch_note(c)}</div>{trial_html}')
        detail = (
            f'<span style="color:#999;">{_bucket_label(c["prev"], c.get("prev_trial"))}</span>'
            f' <span style="color:#bbb;">→</span> '
            f'<span style="color:{style["color"]}; font-weight:700; font-size:15px;">'
            f'{_bucket_label(c["new"], c.get("trial"))}</span>'
            f'{source_html}{breakout_html}{rule_change_html}{trial_html}'
        )
        cards += _card_html(style["icon"], style["color"], style["bg"],
                             f"{c['name']}（{c['code']}）", detail)
    return cards


def _holding_changes_to_plain(changes: list) -> list:
    lines = []
    for c in changes:
        style = HOLDING_STYLE[c["direction"]]
        badge = _source_badge(c.get("source"))
        diff_text = f"（{c['diff']:+.2f}pp）" if c["diff"] is not None else ""
        lines.append(
            f"{style['icon']} {badge}{c['name']}（{c['code']}）：{c['percent']}%{diff_text}"
            f"　[{c['reason']}]"
        )
    return lines


def _holding_changes_to_html(changes: list) -> str:
    cards = ""
    for c in changes:
        style = HOLDING_STYLE[c["direction"]]
        badge = _source_badge(c.get("source"))
        source_html = (
            f'<div style="color:#999; font-size:11px; margin-top:2px;">🔄 {c["source"]}</div>'
            if badge else ""
        )
        diff_text = f"（{c['diff']:+.2f}pp）" if c["diff"] is not None else ""
        detail = (
            f'<span style="color:{style["color"]}; font-weight:700;">{c["percent"]}%{diff_text}</span>'
            f'　<span style="color:#999; font-size:12px;">{c["reason"]}</span>'
            f'{source_html}'
        )
        cards += _card_html(style["icon"], style["color"], style["bg"],
                             f"{c['name']}（{c['code']}）", detail)
    return cards


def _format_amount(value: float) -> str:
    """把FinMind原始金額(元)轉成「億元」，跟財經界慣用單位一致，方便閱讀。"""
    return f"{value / 1e8:.2f}億"


def _contract_liability_to_plain(rows: list) -> list:
    lines = []
    for r in rows:
        badge = _source_badge(r.get("source"))
        pct = f"{r['pct_change']:+.1f}%" if r["pct_change"] is not None else ""
        lines.append(
            f"📈 {badge}{r['name']}（{r['code']}）：{_format_amount(r['value'])}"
            f"（較上季 {_format_amount(r['diff'])}，{pct}）　[{r['date']}季報]"
        )
    return lines


def _contract_liability_to_html(rows: list) -> str:
    cards = ""
    for r in rows:
        badge = _source_badge(r.get("source"))
        source_html = (
            f'<div style="color:#999; font-size:11px; margin-top:2px;">🔄 {r["source"]}</div>'
            if badge else ""
        )
        pct = f"{r['pct_change']:+.1f}%" if r["pct_change"] is not None else ""
        detail = (
            f'<span style="color:#e53935; font-weight:700;">{_format_amount(r["value"])}</span>'
            f'　<span style="color:#999; font-size:12px;">較上季 {_format_amount(r["diff"])}'
            f'（{pct}）・{r["date"]}季報</span>'
            f'{source_html}'
        )
        cards += _card_html("📈", "#e53935", "#fdecea", f"{r['name']}（{r['code']}）", detail)
    return cards


def _code_to_industry_group() -> Dict[str, str]:
    groups = RULES.get("industry_groups", {})
    return {code: group for group, codes in groups.items() for code in codes}


def _industry_group_alerts(long_changes: list, watchlist: list) -> list:
    """
    long_changes裡「新狀態是買進/加碼」的股票，若屬於sop_rules.yaml
    industry_groups裡的某個產業族群，就找同族群、且目前也在watchlist
    內的其他股票，列成提示（純列名單，不判讀該股票自己的訊號狀態，見
    sop_rules.yaml industry_groups區塊註解）。
    """
    code_to_group = _code_to_industry_group()
    watchlist_by_code: Dict[str, str] = {code: name for name, code, _market, _source in watchlist}
    groups = RULES.get("industry_groups", {})

    alerts = []
    for c in long_changes:
        if c["new"] not in ("買進", "加碼") or _trial_switch_note(c) == TRIAL_DOWNGRADE_NOTE:
            continue
        group = code_to_group.get(c["code"])
        if not group:
            continue
        peers = [
            (watchlist_by_code[peer_code], peer_code)
            for peer_code in groups[group]
            if peer_code != c["code"] and peer_code in watchlist_by_code
        ]
        if peers:
            alerts.append({"name": c["name"], "code": c["code"],
                            "new": _bucket_label(c["new"], c.get("trial")),
                            "group": group, "peers": peers})
    return alerts


def _industry_group_to_plain(alerts: list) -> list:
    lines = []
    for a in alerts:
        peers_text = "、".join(f"{name}（{code}）" for name, code in a["peers"])
        lines.append(f"🔗 {a['name']}（{a['code']}）觸發{a['new']}　→　同族群（{a['group']}）觀察：{peers_text}")
    return lines


def _industry_group_to_html(alerts: list) -> str:
    cards = ""
    for a in alerts:
        peers_text = "、".join(f"{name}（{code}）" for name, code in a["peers"])
        detail = (
            f'<span style="color:#999; font-size:12px;">族群：{a["group"]}</span><br/>'
            f'<span style="color:#333;">同族群觀察：{peers_text}</span>'
        )
        cards += _card_html("🔗", "#5c6bc0", "#eef0fb",
                             f"{a['name']}（{a['code']}）觸發{a['new']}", detail)
    return cards


def _load_my_holdings() -> Dict[str, dict]:
    """
    讀 data/my_holdings.csv（真實持股成本，本機/CI secret寫入，不進版控，
    見.gitignore說明）。檔案不存在就回傳空dict，不當錯誤處理——本機沒
    建立這個檔案、或CI的secret還沒設定時，停損提醒單純不會觸發，不影響
    其他通知照常運作。avg_cost不是合法數字（例如還沒填的TBD）的列直接
    跳過，不讓單一筆資料錯誤擋掉整批停損檢查。
    """
    if not MY_HOLDINGS_FILE.exists():
        return {}
    holdings = {}
    with open(MY_HOLDINGS_FILE, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                avg_cost = float(row["avg_cost"])
                shares = int(row["shares"])
            except (KeyError, ValueError):
                continue
            holdings[row["code"]] = {"name": row["name"], "avg_cost": avg_cost, "shares": shares}
    return holdings


def _stop_loss_alerts(holdings: Dict[str, dict], latest_closes: Dict[str, float]) -> list:
    """
    每次執行都重新檢查目前跌幅（不是跟上次比對才觸發），只要還跌破門檻
    就持續提醒，回升到門檻之上才會消失——跟contract_liability_rising
    同一個「每次都列一次維持印象」的設計，不是「有變化才通知」。
    """
    alerts = []
    for code, h in holdings.items():
        close = latest_closes.get(code)
        if close is None or h["avg_cost"] <= 0:
            continue
        loss_pct = (close - h["avg_cost"]) / h["avg_cost"]
        if loss_pct <= STOP_LOSS_THRESHOLD:
            alerts.append({"name": h["name"], "code": code, "avg_cost": h["avg_cost"],
                            "close": close, "loss_pct": loss_pct})
    alerts.sort(key=lambda a: a["loss_pct"])
    return alerts


def _stop_loss_to_plain(alerts: list) -> list:
    lines = []
    for a in alerts:
        lines.append(
            f"🛑 {a['name']}（{a['code']}）：均價{a['avg_cost']:.2f} → 現價{a['close']:.2f}"
            f"（{a['loss_pct']*100:.1f}%）"
        )
    return lines


def _stop_loss_to_html(alerts: list) -> str:
    cards = ""
    for a in alerts:
        detail = (
            f'<span style="color:#999;">均價{a["avg_cost"]:.2f}</span>'
            f' <span style="color:#bbb;">→</span> '
            f'<span style="color:#43a047; font-weight:700; font-size:15px;">'
            f'現價{a["close"]:.2f}（{a["loss_pct"]*100:.1f}%）</span>'
        )
        cards += _card_html("🛑", "#43a047", "#eaf6ec", f"{a['name']}（{a['code']}）", detail)
    return cards


# 📍關鍵價位穿越：純提示區塊（偵測在 key_level_cross.py）。刻意跟買賣判讀
# 完全分開——它不參與計分、不改分類、不寫進 signal_log.csv／signal_changes.csv，
# 區塊標題也直接註明「以SOP結論為準」，避免被當成另一套進出場訊號。
KEY_LEVEL_SECTION_TITLE = "📍 關鍵價位穿越（價位提示，非買賣結論，以 SOP 結論為準）"
KEY_LEVEL_STYLE = {
    "跌破":       {"icon": "📉", "color": "#43a047", "bg": "#eaf6ec"},
    "壓力過不去": {"icon": "🚧", "color": "#fb8c00", "bg": "#fff8e1"},
    "站上":       {"icon": "📈", "color": "#e53935", "bg": "#fdecea"},
}


def _price_text(value: float) -> str:
    """價位顯示：最多兩位小數，但至少留一位（55.0 不要變成看起來像張數的 55）。"""
    text = f"{value:.2f}"
    return text[:-1] if text.endswith("0") else text


def _key_level_detail(row: dict) -> str:
    """一檔一行，卡片標題後面那段文字（純文字版與HTML版共用）。"""
    level = _price_text(row["level"])
    close = _price_text(row["close"])
    if row["kind"] == "壓力過不去":
        return f"最高 {_price_text(row['high'])}，壓力 {level} 過不去，收 {close}"
    note = f"（{row['note']}）" if row.get("note") else ""
    nxt = (f"｜下一關 {_price_text(row['next_level'])}"
           if row.get("next_level") is not None else "")
    return f"收 {close}，{row['kind']}{row['level_name']} {level}{note}{nxt}"


def _key_level_to_plain(rows: list) -> list:
    lines = []
    for r in rows:
        style = KEY_LEVEL_STYLE[r["kind"]]
        badge = _source_badge(r.get("source"))
        lines.append(f"{style['icon']} {badge}{r['name']}（{r['code']}）"
                      f"{_key_level_detail(r)}")
    return lines


def _key_level_to_html(rows: list) -> str:
    cards = ""
    for r in rows:
        style = KEY_LEVEL_STYLE[r["kind"]]
        badge = _source_badge(r.get("source"))
        cards += _card_html(style["icon"], style["color"], style["bg"],
                             f"{badge}{r['name']}（{r['code']}）",
                             _key_level_detail(r))
    return cards


def _summarize_errors(errors: list) -> list:
    """
    把「Fugle 429 Rate limit」這種同一原因、常常一次影響一大串股票的錯誤，
    收斂成一行摘要，避免通知信被幾十行幾乎一樣的錯誤訊息洗版；其他比較
    少見、真的需要留意的錯誤（代碼錯誤、FinMind 額度用盡等）維持逐行列出。
    """
    rate_limited, other = [], []
    for e in errors:
        (rate_limited if "429 Rate limit exceeded" in e else other).append(e)
    summary = list(other)
    if rate_limited:
        names = [e.split("：", 1)[0].removesuffix("短期").removesuffix("長期") for e in rate_limited]
        summary.append(
            f"{len(rate_limited)} 檔短期資料因 Fugle 429 流量限制暫時略過（{'、'.join(names)}），"
            "之後排程會自動重試，不代表訊號有問題"
        )
    return summary


def _build_narrative_summary(long_changes: list,
                              holding_changes: list, contract_liability_rising: list) -> str:
    """
    用規則式文字（不呼叫LLM）把這次異動轉成一段白話摘要，放在信件最前面，
    讓不熟技術指標的人不用先看完所有卡片才知道整體是偏多還是偏空（見
    PRODUCT.md「結論需要用白話說明」）。只統計「轉強(加碼/買進)」「轉弱
    (賣出減碼)」，轉成「觀望」的不特別強調方向，維持簡單。
    """
    def _tally(changes):
        weakened = [c for c in changes if _trial_switch_note(c) == TRIAL_DOWNGRADE_NOTE]
        up = [c["name"] for c in changes
              if BUCKET_ORDER.get(c["new"], 9) <= 1 and c not in weakened]
        down = [c["name"] for c in changes if c["new"] == "賣出減碼" or c in weakened]
        return up, down

    parts = []
    if long_changes:
        up, down = _tally(long_changes)
        bits = []
        if up:
            bits.append(f"{len(up)}檔轉強（{'、'.join(up)}）")
        if down:
            bits.append(f"{len(down)}檔轉弱（{'、'.join(down)}）")
        if bits:
            parts.append(f"📅長線：{'，'.join(bits)}。")

    if holding_changes:
        up = [c["name"] for c in holding_changes if c["direction"] == "上升"]
        down = [c["name"] for c in holding_changes if c["direction"] == "下降"]
        bits = []
        if up:
            bits.append(f"{len(up)}檔大戶持股上升（{'、'.join(up)}）")
        if down:
            bits.append(f"{len(down)}檔下降（{'、'.join(down)}）")
        parts.append(f"🏦大戶動向：{'，'.join(bits)}。")

    if contract_liability_rising:
        names = "、".join(r["name"] for r in contract_liability_rising)
        parts.append(f"📈合約負債本季持續上升：{names}（每週固定提醒，非新異動）。")

    return " ".join(parts)


def _narrative_summary_html(summary: str) -> str:
    if not summary:
        return ""
    return (
        '<div style="background:#eef3fb; border-radius:6px; padding:10px 14px; '
        'margin-bottom:16px; color:#333; font-size:13px; line-height:1.6;">'
        f'💡 {summary}</div>'
    )


def build_change_email(today: str, long_changes: list,
                        holding_changes: list, contract_liability_rising: list,
                        industry_group_alerts: list, stop_loss_alerts: list,
                        errors: list, basis: str, key_level_rows: list = ()) -> tuple:
    errors = _summarize_errors(errors)
    summary = _build_narrative_summary(long_changes, holding_changes,
                                        contract_liability_rising)
    plain_lines = [f"但丁股票SOP 訊號異動通知（{today}）", basis]
    if summary:
        plain_lines += ["", summary]
    if stop_loss_alerts:
        plain_lines += ["", "🛑 停損提醒（個人持股成本，非SOP結論）：", ""] + _stop_loss_to_plain(stop_loss_alerts)
    if long_changes:
        plain_lines += ["", HORIZON_LABEL["長期"] + "異動：", ""] + _changes_to_plain(long_changes)
    if key_level_rows:
        plain_lines += ["", KEY_LEVEL_SECTION_TITLE + "：", ""] + _key_level_to_plain(key_level_rows)
    if holding_changes:
        plain_lines += ["", "🏦 大股東(>400張)持股動向：", ""] + _holding_changes_to_plain(holding_changes)
    if contract_liability_rising:
        plain_lines += ["", "📈 合約負債上升中（每週一提醒）：", ""] + _contract_liability_to_plain(contract_liability_rising)
    if industry_group_alerts:
        plain_lines += ["", "🔗 族群聯動提示：", ""] + _industry_group_to_plain(industry_group_alerts)
    if errors:
        plain_lines += ["", "⚠️ 以下股票資料取得失敗："] + errors
    plain = "\n".join(plain_lines)

    html_body = _narrative_summary_html(summary)
    html_body += _section_html("🛑 停損提醒（個人持股成本，非SOP結論）", _stop_loss_to_html(stop_loss_alerts))
    html_body += _section_html(HORIZON_LABEL["長期"] + "異動", _changes_to_html(long_changes))
    html_body += _section_html(KEY_LEVEL_SECTION_TITLE, _key_level_to_html(key_level_rows))
    html_body += _section_html("🏦 大股東(>400張)持股動向", _holding_changes_to_html(holding_changes))
    html_body += _section_html("📈 合約負債上升中（每週一提醒）", _contract_liability_to_html(contract_liability_rising))
    html_body += _section_html("🔗 族群聯動提示", _industry_group_to_html(industry_group_alerts))
    if errors:
        err_html = "".join(f"<div>⚠️ {e}</div>" for e in errors)
        html_body += (
            '<div style="margin-top:16px; padding:10px 14px; background:#fff8e1; '
            'border-radius:4px; color:#8a6d00; font-size:12px;">' + err_html + "</div>"
        )
    html = _html_wrap("但丁股票SOP 訊號異動通知", f"{today}｜{basis}", html_body)
    return plain, html


def _check_long(code: str, market: str, api_token: str, fugle_api_key: str):
    """
    長期：週+日+60分+5分一起丟進同一次combine_timeframes()（見本檔開頭
    2026-10-20同日說明）——跟首頁「長線留倉」不同，首頁為了整份清單載入
    速度，刻意不帶Fugle Key（見home.py analyze_stock()）；這裡是排程批次
    不受頁面載入時間限制，讓現成的combine_timeframes_ambiguous_guard能
    真的接管，避免只看週+日就把「部分週期翻多」誤判成「加碼」。
    fugle_api_key為空字串、或market!="TW"時，full_check()會自動略過
    60分/5分，優雅退回只看週+日的舊行為。
    回傳 (分類, 收盤, 資料日期, 是否帶量突破確認, 均線加碼衝突, 是否試單,
    關鍵價位事件, 錯誤訊息)——資料日期是日K
    最後一根的實際交易日，用來讓 signal_log.csv 記錄真正的交易日而不是
    呼叫當下的系統日期（見 append_signal_log()）。「帶量突破確認」只要任一
    週期的三角收斂帶量突破事件成立就算True（見sop_decision.py Verdict.
    volume_breakout_confirmed），純粹讀取既有判讀結果附帶的旗標，不影響
    分類本身。「關鍵價位事件」同樣只是附帶提示（見key_level_cross.py），
    重用這裡已經抓回來的日K、不多打一次API，算不出來就是None。
    """
    try:
        # include_dataframes=True 只為了把 60分/5分 的K棒順手存檔（見
        # intraday_archive.py 開頭說明：那層短線否決無法回測，只能從現在
        # 開始累積）。這裡不會多打一次 Fugle API——要的就是判讀當下已經抓
        # 回來的同一份資料。DataFrame 在本函式結束就離開作用域，不會像
        # full_check() docstring 擔心的那樣整份清單一起留在記憶體裡。
        result = full_check(code, market, api_token, fugle_api_key, "2024-01-01",
                            include_dataframes=True)
        for tf, df in result.get("原始資料", {}).items():
            if tf in ("60分", "5分"):
                iar.collect(df, tf, code)
        breakout = any(d.get("帶量突破") for d in result.get("各週期明細", {}).values())
        # 2026-12-06：「平台守住 vs 均線否決加碼」的衝突案例，各週期各自
        # 判，純粹讀取既有判讀結果附帶的欄位（見sop_decision.Verdict.
        # ma_add_conflict），不影響分類本身。
        conflicts = [
            d["均線加碼衝突"] for d in result.get("各週期明細", {}).values()
            if d.get("均線加碼衝突")
        ]
        bucket = classify_final(result["最終建議"])
        # 日線是試單、但被週線或60分/5分否決時，最終分類不是買進，就不算試單
        trial = bucket == "買進" and bool(result.get("各週期明細", {}).get("日", {}).get("試單"))
        # 關鍵價位提示自己 try 一次：它只是附帶提示，壞掉不可以把整檔的SOP
        # 判讀一起拖下水（外層的 except 會讓這檔變成「抓不到資料」直接略過）。
        try:
            key_event = klc.detect(result.get("原始資料", {}).get("日"))
        except Exception:  # noqa: BLE001
            key_event = None
        return (bucket, result.get("收盤"),
                result.get("資料日期"), breakout, conflicts, trial, key_event, None)
    except Exception as exc:  # noqa: BLE001
        return None, None, None, False, [], False, None, str(exc)


def _check_holding(code: str, market: str):
    """
    大股東(>400張)持股比例最新一週狀態，資料來自本地TDCC歷史檔（見
    holding_shares.py），只有台股個股/ETF適用（TDCC只涵蓋台股集保庫存，
    美股/大盤指數一律回傳None）。回傳 date/percent/diff/direction/signal，
    本地歷史還沒累積到資料（檔案不存在、這檔股票剛加進觀察清單）就回傳
    None——這是正常情況，不是錯誤，呼叫端不計入errors、不會出現在通知信
    的失敗清單裡。
    """
    if market != "TW":
        return None
    try:
        trend = fetch_major_holder_trend(code)
        if trend.empty:
            return None
        signals = compute_consecutive_signals(trend, n=HOLDING_CONSECUTIVE_N)
        latest = signals.iloc[-1]
        diff = latest["diff"]
        return {
            "date": latest["date"].strftime("%Y-%m-%d"),
            "percent": round(float(latest["percent"]), 2),
            "diff": None if pd.isna(diff) else round(float(diff), 2),
            "direction": latest["direction"],
            "signal": latest["signal"],
        }
    except Exception:
        return None  # 大戶持股是輔助訊號，資料源問題不影響主流程、不當成通知失敗


def _holding_reason(holding: dict) -> Optional[str]:
    """
    判斷這週的大戶持股狀態夠不夠「值得寄信」，回傳觸發原因文字（用於
    通知信顯示），兩個條件都不成立就回傳None（不寄）：
        1. 連續HOLDING_CONSECUTIVE_N週同向（signal非空）
        2. 單週漲跌幅度 >= HOLDING_JUMP_THRESHOLD 個百分點（即使方向
           前後不一致、湊不滿連續N週，單週劇變也可能是重要訊號）
    """
    if holding["signal"] == "籌碼連續集中":
        return f"連續{HOLDING_CONSECUTIVE_N}週上升"
    if holding["signal"] == "籌碼連續分散":
        return f"連續{HOLDING_CONSECUTIVE_N}週下降"
    if holding["diff"] is not None and abs(holding["diff"]) >= HOLDING_JUMP_THRESHOLD:
        return "單週劇變"  # 實際漲跌幅度另外顯示在旁邊，這裡不重複數字
    return None


def _check_contract_liability(code: str, market: str, api_token: str, check_today: bool):
    """
    合約負債最新一季 vs 上一季的變化。check_today為False（今天不是台灣
    時間週一）時直接回傳None、完全不打FinMind API——財報季更新，天天查
    沒意義，只在週一查一次即可（見_is_monday_in_taiwan()）。只支援台股
    個股/ETF（FinMind財報資料的涵蓋範圍），資料源沒有這個科目、抓取
    失敗都回傳None，呼叫端視為「不適用」，不算錯誤。
    """
    if not check_today or market != "TW":
        return None
    try:
        trend = fetch_contract_liability_trend(code, api_token)
        return compute_latest_change(trend)
    except Exception:
        return None


def main() -> None:
    api_token = os.environ.get("FINMIND_TOKEN", "")
    fugle_api_key = os.environ.get("FUGLE_API_KEY", "")
    gmail_address = os.environ.get("GMAIL_ADDRESS", "")
    gmail_app_password = os.environ.get("GMAIL_APP_PASSWORD", "")
    if not gmail_address or not gmail_app_password:
        raise SystemExit("缺少環境變數 GMAIL_ADDRESS 或 GMAIL_APP_PASSWORD，無法寄信。")
    if not fugle_api_key:
        print("⚠️ 未設定 FUGLE_API_KEY，長期判讀會略過60分/5分同步確認，只看週+日（舊行為）。")

    # 這裡一定要用taiwan_today()、不能用date.today()：notify.yml的cron
    # 刻意排在UTC前一天22:00~23:00觸發，讓GitHub Actions runner的UTC
    # 日期比台灣日期晚一天算，如果today還是用UTC，_already_ran_today()
    # 可能誤判成「今天已經跑過」，讓整天的批次跟email通通被跳過（實際
    # 發生過的bug，見code-review）。
    today = str(taiwan_today())
    if _already_ran_today(today):
        print(f"{today}：今天已經跑過一次了（可能是備援排程時間點重複觸發），跳過本次執行，不重複判讀、不重複寄信。")
        return

    # 每天執行時順便存一份上櫃法人快照（TPEx開放資料只有「最新一天」，
    # 靠每天存檔累積，才能在每週一算出「本週法人買賣超排行」，見
    # institutional_ranking.py）。存檔失敗不影響本次通知主流程。同樣要用
    # taiwan_today()，理由同上。
    try:
        archived = ir.archive_tpex_snapshot(taiwan_today())
        print(f"上櫃法人快照已存檔：{archived}" if archived else "上櫃法人快照抓取失敗或無資料，略過本次存檔")
    except Exception as exc:  # noqa: BLE001
        print(f"上櫃法人快照存檔發生例外（不影響本次通知）：{exc}")

    last_state = load_last_state()
    last_logged = _load_last_logged()
    is_first_run = not last_state

    new_state = {}
    long_changes, holding_changes = [], []
    key_level_rows = []
    conflict_rows = []
    contract_liability_rising = []
    latest_closes: Dict[str, float] = {}
    errors = []
    log_rows = []
    check_contract_liability_today = _is_monday_in_taiwan()

    def _check_one(name, code, market, source):
        (long_bucket, long_close, long_date, long_breakout, long_conflicts, long_trial,
         long_key_event, long_err) = _check_long(code, market, api_token, fugle_api_key)
        holding = _check_holding(code, market)
        contract_liability = _check_contract_liability(
            code, market, api_token, check_contract_liability_today)
        return (name, code, market, source, long_bucket, long_close, long_date, long_breakout,
                long_conflicts, long_trial, long_key_event, long_err, holding,
                contract_liability)

    watchlist = full_watchlist()
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        futures = [
            executor.submit(_check_one, name, code, market, source)
            for name, code, market, source in watchlist
        ]
        for future in concurrent.futures.as_completed(futures):
            (name, code, market, source, long_bucket, long_close, long_date, long_breakout,
             long_conflicts, long_trial, long_key_event, long_err, holding,
             contract_liability) = future.result()

            if long_err is not None:
                errors.append(f"{name}（{code}）長期：{long_err}")
            if long_bucket is None:
                continue  # 長期是核心判讀，抓不到就整檔略過

            if long_close is not None:
                latest_closes[code] = long_close

            key = f"{code}_{market}"
            prev = last_state.get(key)
            # 大戶持股抓取失敗(holding=None，通常是TDCC暫時連不上)時，沿用
            # 上次成功記錄的基準、不要覆蓋成None——不然下次抓成功時會拿
            # None去跟新資料比對日期，被誤判成「新的一週」而重複觸發已經
            # 發過的持股通知（見code-review發現的bug）。這裡只影響「存進
            # state檔的值」，下面判斷要不要觸發holding_changes通知，仍然
            # 只看這次「真的抓到」的holding，不會因為沿用舊值就誤觸發。
            holding_to_store = holding if holding is not None else (prev.get("大戶") if prev else None)
            new_state[key] = {"名稱": name, "代碼": code, "長期": long_bucket, "試單": long_trial,
                               "來源": source, "大戶": holding_to_store}

            log_rows.append({"name": name, "code": code, "market": market,
                              "horizon": "長期", "close": long_close, "signal": long_bucket,
                              "date": long_date})

            # 📍關鍵價位穿越：涵蓋整份清單（不像長期異動只在分類改變時才列），
            # 但「資料日期跟signal_log.csv上一筆相同」時不重複提示——休市日或
            # 備援排程重跑會抓到同一根日K，同一個穿越事件不該每天再講一次。
            # （_already_ran_today() 只擋得住「同一個日曆日」重跑，擋不住隔天
            # 休市抓到同一根K棒。）
            if long_key_event and str(long_date) != (last_logged.get((code, market))
                                                      or ("", ""))[0]:
                key_level_rows.append({"name": name, "code": code, "market": market,
                                        "source": source, **long_key_event})

            for conflict in long_conflicts:
                conflict_rows.append({**conflict, "code": code, "name": name,
                                       "data_date": str(long_date)[:10] if long_date else ""})

            if prev:
                # 試單與波段買進互轉：分類都是「買進」，但可投入的部位不同，也要通知。
                # 舊狀態沒有「試單」欄位時不知道上次是哪一種，不算異動。
                trial_switch = (prev.get("長期") == long_bucket == "買進"
                                and prev.get("試單") is not None
                                and prev["試單"] != long_trial)
                if prev.get("長期") and (prev["長期"] != long_bucket or trial_switch):
                    # 同一根日K、同一個收盤價，分類卻變了 → 不是行情造成的
                    rule_change = (long_close is not None and last_logged.get((code, market))
                                   == (str(long_date), str(long_close)))
                    long_changes.append({"name": name, "code": code, "market": market, "source": source,
                                          "prev": prev["長期"], "new": long_bucket, "close": long_close,
                                          "breakout": long_breakout, "trial": long_trial,
                                          "prev_trial": prev.get("試單"),
                                          "rule_change": rule_change})
                # 大戶持股是週頻資料，同一週內天天重跑不該重複寄信，只有
                # 「這週的資料日期」跟上次記錄到的不一樣時才可能是新一週的
                # 結果，才需要判斷這週夠不夠格觸發通知（見_holding_reason）。
                prev_holding_date = (prev.get("大戶") or {}).get("date")
                if holding and holding["date"] != prev_holding_date:
                    reason = _holding_reason(holding)
                    if reason:
                        holding_changes.append({"name": name, "code": code, "market": market,
                                                 "source": source, "percent": holding["percent"],
                                                 "diff": holding["diff"], "direction": holding["direction"],
                                                 "reason": reason})

            # 合約負債刻意不做「跟上次比對才通知」，每週一只要目前最新一季
            # 比上一季高，就列出來——同一批股票連續出現很多週是設計如此
            # （見check_contract_liability_today相關註解），提醒使用者維持
            # 印象，不是在報告「新的變化」。
            if contract_liability and contract_liability["direction"] == "上升":
                contract_liability_rising.append({
                    "name": name, "code": code, "market": market, "source": source,
                    **contract_liability,
                })

    # 分K存檔：集中在整份清單跑完後一次寫出（見intraday_archive.py開頭
    # 說明）。放在is_first_run提早return之前，否則啟用通知的第一天會漏存
    # 一次——而第一次執行正好是lookback帶回最多歷史、最值得存的那次。
    # 存檔失敗純屬附帶副產品，不影響本次通知主流程。
    try:
        archived_bars = iar.flush()
        if archived_bars:
            print("分K存檔：" + "、".join(
                f"{tf} 新增{n}個交易日" for tf, n in sorted(archived_bars.items())))
    except Exception as exc:  # noqa: BLE001
        print(f"分K存檔發生例外（不影響本次通知）：{exc}")

    basis = _data_basis(log_rows)
    save_state(new_state)
    append_signal_log(today, log_rows)
    # 試單與波段買進互轉只寄信、不寫檔：這份紀錄只記四類分類的改變
    append_signal_changes([c for c in long_changes if c["prev"] != c["new"]], "長期")
    # 規則衝突紀錄：寫檔失敗純屬附帶副產品，不影響本次通知主流程
    try:
        written = src_conflicts.append_conflicts(conflict_rows)
        if written:
            print(f"規則衝突紀錄：新增{written}筆（平台守住 vs 均線否決加碼，待問老師優先順序）")
    except Exception as exc:  # noqa: BLE001
        print(f"寫入規則衝突紀錄發生例外（不影響本次通知）：{exc}")

    if is_first_run:
        plain, html = build_first_run_email(today, new_state, basis)
        send_email(f"[但丁股票SOP] 通知已啟用（{today}）", plain, html, gmail_address, gmail_app_password)
        # 刻意不印信件內容（見下方寄出異動通知處的說明）
        print(f"{today}：已寄出啟用通知信（起始{len(new_state)}檔）。")
        return

    # 停損提醒每次都重新檢查（不是比對上次才觸發），要排在早退判斷之前，
    # 否則沒有其他SOP訊號異動、但部位仍跌破門檻的日子會被提早return跳過。
    stop_loss_alerts = _stop_loss_alerts(_load_my_holdings(), latest_closes)

    if not long_changes and not holding_changes \
            and not contract_liability_rising and not stop_loss_alerts \
            and not key_level_rows:
        print(f"{today}：無訊號變化，不寄信。")
        if errors:
            print("以下股票取得資料失敗：\n" + "\n".join(errors))
        return

    industry_group_alerts = _industry_group_alerts(long_changes, watchlist)

    long_changes.sort(key=lambda c: BUCKET_ORDER.get(c["new"], 9))
    holding_changes.sort(key=lambda c: 0 if c["direction"] == "上升" else 1)
    contract_liability_rising.sort(key=lambda c: c.get("pct_change") or 0, reverse=True)
    key_level_rows.sort(key=klc.sort_key)
    plain, html = build_change_email(today, long_changes, holding_changes,
                                      contract_liability_rising, industry_group_alerts,
                                      stop_loss_alerts, errors, basis, key_level_rows)
    send_email(f"[但丁股票SOP] 訊號異動通知（{today}）", plain, html, gmail_address, gmail_app_password)
    # 2026-12-27：這裡原本是 print(plain)，等於把整封信印進 GitHub Actions
    # 的 run log——而 🛑停損提醒 區塊帶著 data/my_holdings.csv 來的均價、
    # 現價、虧損%，這個 repo 是公開的，run log 任何人都看得到。信件內容
    # 本身不變（是寄給使用者自己的），stdout 只留「有沒有寄、各區塊幾筆」
    # 這種不含個人資料的摘要。見 test_notify_email_stdout_privacy.py。
    # print 放在 send_email 之後：寄信失敗會直接拋例外，不會先印出「已寄信」。
    print(f"{today}：已寄信（長期異動{len(long_changes)}筆、"
          f"大戶異動{len(holding_changes)}筆、"
          f"合約負債{len(contract_liability_rising)}筆、"
          f"族群聯動{len(industry_group_alerts)}筆、"
          f"停損提醒{len(stop_loss_alerts)}筆、"
          f"關鍵價位{len(key_level_rows)}筆）。")


if __name__ == "__main__":
    main()

"""
Jason在群組聊天裡提到的股票，每週輪替觀察清單。

跟institutional_ranking.py／youtube_stock_mentions.py同一套「每週一
覆寫」邏輯：從一份Google試算表（Jason的聊天記錄，由某種自動化把訊息
匯入試算表，這裡只負責讀）抓LOOKBACK_DAYS天內的訊息，比對每則訊息
「有沒有提到」某檔股票，覆寫進data/weekly_jason_picks.json，隔週一
再被下一次執行覆蓋掉。跟固定清單（STOCK_NAME_MAP）已經有的代碼會被
排除，確保排出來的都是清單外的新面孔。

資料來源：Google試算表，欄位固定是「時間,寄件人,訊息內容」。需要兩個
環境變數／secrets（程式碼與repo裡都不會出現真實值）：
- `JASON_SHEET_ID`：試算表ID
- `GOOGLE_SERVICE_ACCOUNT_JSON`：服務帳戶金鑰JSON的完整內容（跟
  google_sheets_store.py同一把金鑰、同一套建立client的方式）

2026-12-27：原本是打公開的CSV匯出網址（`/export?format=csv`），靠試算表
維持「知道連結的人都能檢視」。那等於把別人的聊天記錄放在一個只要知道
網址就能讀的地方，而網址就寫在這個公開repo的程式碼裡。改成服務帳戶讀取
之後，試算表可以收回成「僅限特定人」、只分享給服務帳戶的email。
任一個環境變數沒設、或讀取失敗，fetch_messages()一律回傳None（＝抓取
失敗），呼叫端會保留上週名單、不會把名單洗成空的。

隱私：這裡只把「提到哪些代號」算出來存檔，**不存訊息原文**——
data/weekly_jason_picks.json 是進版控的（公開repo），只留代號、名稱、
最後提及日期與提及次數。原文只在記憶體裡走一趟比對就丟掉。

「有沒有提到」用兩種規則做代號比對，因為Jason的訊息型態差異很大：
1. 短訊息（長度<=SHORT_MSG_THRESHOLD，去掉網址之後）：例如「買些6274」
   「6173要減資」，這種Jason自己打的短句，只要出現有效股票代號就直接
   採信，不用旁邊有公司名稱陪襯──他打字不會意外打出一個剛好是股票
   代號的數字。
2. 長訊息（例如轉貼的新聞全文、公司重大訊息公告）：代號附近
   (PROXIMITY_WINDOW字元內)要出現對應公司名稱前2個字才算確認，避免
   長文裡的年份、金額等數字剛好對到某檔冷門股代號（跟
   youtube_stock_mentions.py用同一個理由/同一套邏輯）。
兩種規則都會先把「數字-數字」型態的價格區間（例如"1435-1460都可"）
從文字裡拿掉，不然會被誤判成兩檔股票代號。

用法：
    python3 jason_stock_mentions.py rotate   # 每週一執行：算最近兩週提到的股票、覆寫輪替名單
"""

import json
import os
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

from stock_core import fetch_finmind

DATA_DIR = Path(__file__).parent / "data"
WEEKLY_PICKS_FILE = DATA_DIR / "weekly_jason_picks.json"

_SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets.readonly",
    "https://www.googleapis.com/auth/drive.readonly",
]
SENDER_FILTER = "Jason"  # 試算表目前只有Jason的訊息，篩選是防呆，避免以後變成多人群組時混進別人的話
SOURCE_LABEL = "Jason提及"

LOOKBACK_DAYS = 14  # 近兩週，跟institutional_ranking/youtube_stock_mentions同一個節奏
SHORT_MSG_THRESHOLD = 80  # 字元數，去URL/價格區間之後；以內＝Jason自己的短句，以上＝可能是轉貼長文
PROXIMITY_WINDOW = 20  # 長訊息裡，股票代號跟公司名稱要在文字上相距多近才算「確認提到」

_URL_RE = re.compile(r"https?://\S+")
_PRICE_RANGE_RE = re.compile(r"\d{3,6}\s*[-~至到]\s*\d{3,6}")  # 例如"1435-1460"是價格區間，不是兩檔代號
_CODE_RE = re.compile(r"(?<!\d)\d{4}(?!\d)")


def _build_client():
    """用`GOOGLE_SERVICE_ACCOUNT_JSON`建立gspread client，沒設定或金鑰
    格式不對就回傳None（呼叫端視為抓取失敗）。`gspread`/`google-auth`
    刻意延遲到這裡才import，跟google_sheets_store._build_client()同一套
    理由：只用其他功能的環境沒裝這兩個套件時，這個模組本身仍可被import。"""
    raw_json = os.environ.get("GOOGLE_SERVICE_ACCOUNT_JSON", "")
    if not raw_json:
        print("⚠️ 未設定 GOOGLE_SERVICE_ACCOUNT_JSON")
        return None
    # 2026-12-27：secret 存錯值（貼成試算表ID、貼到帶 # 的註解行、剪貼簿
    # 是空的…）時，json.loads 只會丟 "Expecting value: line 1 column 1"，
    # 看不出存進去的到底是什麼。這裡印「形狀」而非內容——長度足以分辨
    # （正常的金鑰JSON約2400 bytes，試算表ID是44），而長度與一個布林值
    # 不會洩漏憑證本身。
    if not raw_json.lstrip().startswith("{"):
        print(f"⚠️ GOOGLE_SERVICE_ACCOUNT_JSON 不是 JSON：長度 {len(raw_json)}，"
              f"未以 '{{' 開頭（金鑰JSON應約2400 bytes；若長度是44，很可能誤貼成試算表ID）")
        return None
    import gspread
    from google.oauth2.service_account import Credentials

    credentials = Credentials.from_service_account_info(
        json.loads(raw_json), scopes=_SCOPES)
    return gspread.authorize(credentials)


def fetch_messages(sheet_id: Optional[str] = None,
                    lookback_days: int = LOOKBACK_DAYS) -> Optional[List[dict]]:
    """
    用服務帳戶讀Google試算表（見模組docstring的兩個環境變數），只回傳
    lookback_days天內、寄件人符合SENDER_FILTER的訊息。
    回傳 [{time, text}]；「這段期間真的沒有符合的訊息」回傳空list，但
    「根本抓不到試算表」（沒設環境變數、服務帳戶沒被分享、網路問題、
    格式解析失敗等）回傳 None——呼叫端要能分辨這兩種情況，不然會把
    「抓取失敗」誤判成「這週真的沒有任何提及」，把上週好不容易累積的
    輪替名單洗成空的。
    """
    sheet_id = sheet_id or os.environ.get("JASON_SHEET_ID", "")
    if not sheet_id:
        print("⚠️ 未設定 JASON_SHEET_ID")
        return None
    try:
        client = _build_client()
        if client is None:
            return None
        rows = client.open_by_key(sheet_id).sheet1.get_all_records()
    except Exception as exc:  # noqa: BLE001
        # 2026-12-27：原本這裡靜靜吞掉例外，CI上只看得到最外層那句籠統的
        # 「抓取失敗」，分不出是金鑰JSON壞掉、API沒啟用、服務帳戶沒被分享、
        # 還是工作表名稱對不上，等於每次失敗都要重猜一輪。例外類別+訊息
        # 直接印出來；GitHub Actions 會自動把 secret 的值遮成 ***，所以
        # 試算表ID/金鑰不會因為這行而外洩。
        print(f"⚠️ 讀取試算表失敗：{type(exc).__name__}: {exc}")
        return None

    cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)
    messages = []
    try:
        for row in rows:
            if row.get("寄件人") != SENDER_FILTER:
                continue
            text = str(row.get("訊息內容") or "").strip()
            if not text:
                continue
            try:
                sent_at = datetime.fromisoformat(
                    str(row.get("時間") or "").replace("Z", "+00:00"))
                # 比較放在同一個try裡：如果「時間」欄位不巧沒有時區資訊
                # （.replace("Z", ...)沒生效，例如試算表匯出格式改變、或
                # 手動編輯過的儲存格），fromisoformat會回傳naive
                # datetime，拿去跟aware的cutoff比較會丟TypeError——這裡
                # 一起接住，只跳過這一列訊息，不能讓它往外傳到下面的
                # `except Exception: return []`，不然一列格式異常就會
                # 讓整週的訊息全部被丟棄。
                if sent_at < cutoff:
                    continue
            except (KeyError, ValueError, TypeError):
                continue
            messages.append({"time": sent_at.isoformat(), "text": text})
    except Exception:
        return None
    return messages


def fetch_stock_universe(token: str = "") -> Optional[Dict[str, str]]:
    """回傳 {股票代號: 公司名稱}，涵蓋全部上市櫃（FinMind TaiwanStockInfo）；
    抓取失敗回傳None（不是空dict），理由跟fetch_messages()一樣：呼叫端要
    分得出「失敗」跟「查到但沒資料」。TaiwanStockInfo是全市場靜態清單，
    不需要data_id/日期區間，沿用stock_core.fetch_finmind()帶空字串即可，
    跟其他模組共用同一套FinMind呼叫/錯誤處理邏輯。"""
    try:
        df = fetch_finmind("TaiwanStockInfo", "", "", "", token)
    except Exception as exc:  # noqa: BLE001
        print(f"⚠️ FinMind TaiwanStockInfo 抓取失敗：{type(exc).__name__}: {exc}")
        return None
    if df.empty:
        return {}
    return dict(zip(df["stock_id"].astype(str).str.strip(), df["stock_name"].astype(str).str.strip()))


def _clean_text(text: str) -> str:
    text = _URL_RE.sub(" ", text)
    text = _PRICE_RANGE_RE.sub(" ", text)
    return text


def extract_codes(text: str, stock_universe: Dict[str, str],
                   short_threshold: int = SHORT_MSG_THRESHOLD,
                   window: int = PROXIMITY_WINDOW) -> set:
    """
    從一則訊息裡找出「確認提到」的股票代號，見模組docstring的規則1/2。
    """
    cleaned = _clean_text(text)
    found = set()

    if len(cleaned) <= short_threshold:
        for m in _CODE_RE.finditer(cleaned):
            if m.group() in stock_universe:
                found.add(m.group())
        return found

    for m in _CODE_RE.finditer(cleaned):
        code = m.group()
        name = stock_universe.get(code)
        if not name:
            continue
        start, end = max(0, m.start() - window), min(len(cleaned), m.end() + window)
        context = cleaned[start:end]
        name_key = name[:min(2, len(name))]
        if name_key and name_key in context:
            found.add(code)
    return found


def compute_weekly_mentions(exclude_codes: set, token: str = "",
                             lookback_days: int = LOOKBACK_DAYS) -> Optional[dict]:
    """
    掃過近lookback_days天Jason的訊息，回傳提到哪些（清單外的）股票。
    結構：
        {generated_at, lookback_days,
         mentions: [{code, name, last_mentioned, mention_count}]}
    2026-12-27：刻意不再存訊息原文（原本每則截60字存進mentions[].messages）
    ——這份json進版控、repo是公開的，別人的聊天內容不該被留在裡面。
    last_mentioned只到「日期」不到時分秒，mention_count是純計數。
    只要試算表或FinMind任一個資料源「真的抓取失敗」（不是抓到但沒資料），
    就回傳None，呼叫端要據此保留上一份輪替名單、不要拿這次的失敗結果去
    覆寫。
    """
    messages = fetch_messages(None, lookback_days)
    stock_universe = fetch_stock_universe(token)
    if messages is None or stock_universe is None:
        return None

    mentions: Dict[str, dict] = {}
    for msg in messages:
        mentioned_on = msg["time"][:10]  # ISO字串的YYYY-MM-DD，不留時分秒
        for code in extract_codes(msg["text"], stock_universe):
            if code in exclude_codes:
                continue
            entry = mentions.setdefault(
                code, {"name": stock_universe[code], "last_mentioned": "", "mention_count": 0})
            entry["mention_count"] += 1
            entry["last_mentioned"] = max(entry["last_mentioned"], mentioned_on)

    return {
        "generated_at": date.today().isoformat(),
        "lookback_days": lookback_days,
        "mentions": [
            {"code": code, "name": info["name"],
             "last_mentioned": info["last_mentioned"],
             "mention_count": info["mention_count"]}
            for code, info in sorted(mentions.items())
        ],
    }


def save_weekly_mentions(result: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    WEEKLY_PICKS_FILE.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


def load_weekly_mentions() -> dict:
    if not WEEKLY_PICKS_FILE.exists():
        return {}
    try:
        return json.loads(WEEKLY_PICKS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def rotating_watchlist() -> list:
    """
    給 notify_email.py 用的清單格式：[(name, code, market, source_label), ...]，
    跟institutional_ranking.rotating_watchlist()/youtube_stock_mentions.
    rotating_watchlist()同一個慣例（market固定回傳"TW"）。
    """
    picks = load_weekly_mentions()
    return [(m["name"], m["code"], "TW", SOURCE_LABEL) for m in picks.get("mentions", [])]


if __name__ == "__main__":
    import sys

    from stock_core import STOCK_NAME_MAP

    cmd = sys.argv[1] if len(sys.argv) > 1 else "rotate"
    existing_codes = {code for _, (code, _market) in STOCK_NAME_MAP.items()}

    if cmd == "rotate":
        token = os.environ.get("FINMIND_TOKEN", "")
        result = compute_weekly_mentions(existing_codes, token)
        if result is None:
            print("本次抓取失敗（缺少JASON_SHEET_ID/GOOGLE_SERVICE_ACCOUNT_JSON，"
                  "或試算表/FinMind連不上），保留上次的輪替名單不覆寫。")
        else:
            save_weekly_mentions(result)
            # 只印代號，不印完整json：這支腳本由GitHub Actions執行，run log
            # 在公開repo上任何人都看得到（原本印整份json，裡面還帶著聊天原文）
            codes = "、".join(m["code"] for m in result["mentions"])
            print(f"本週Jason提及（清單外）{len(result['mentions'])}檔{'：' + codes if codes else ''}")
    else:
        print(f"未知指令：{cmd}（可用 rotate）")
        sys.exit(1)

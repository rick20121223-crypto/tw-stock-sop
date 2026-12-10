"""
把 sop_rules.yaml 裡所有 status: pending 的待確認項目，導出成一份「要問
但丁老師的清單」（Markdown），寫到 docs/ask-dante-pending-params.md。

兩個來源刻意分開處理，因為性質不同：
  - entry_rules：參數沒填就不發試單/加碼訊號的閘門，所以「合計還缺 N 項」
    專指這一批（test_export_pending_questions.py 鎖著那個等式，不要把其他
    東西混進去）。
  - pending_questions：既有規則跟老師說法可能對不上的語意問題。不擋任何
    訊號，但答案可能改掉既有規則的數字或作用方向，另成一節附在合計之後。

為什麼要用程式生成而不是手寫一份：老師每回答一題就會有參數從 pending
變成填好的值，手寫的清單一定會跟設定檔脫鉤——問到一半分不清哪題已經問
過、哪題還沒。重跑這支程式就重新生成，清單永遠等於「設定檔裡現在還缺
的東西」。

用法（在專案資料夾內執行）：
    python3 export_pending_questions.py
"""

from pathlib import Path

import yaml

RULES_PATH = Path(__file__).with_name("sop_rules.yaml")
OUT_PATH = Path(__file__).parent / "docs" / "ask-dante-pending-params.md"
CONFLICTS_PATH = Path(__file__).parent / "data" / "sop_rule_conflicts.csv"

# 區段順序＝建議問老師的順序：先定方向的放前面，純填數字的放後面。
# ⚠️ entry_rules 新增區塊時這裡一定要跟著加，否則那區的問題會從導出的清單
# 裡悄悄消失（test_export_pending_questions.py 有一項專門鎖這件事）。
SECTIONS = [
    ("ma_projection_bars", "均線斜率判定（扣抵）"),
    ("trial", "試單（第一次進場）"),
    ("add_position", "加碼"),
    ("sizing", "部位比例"),
    ("ma_naming", "均線命名對應"),
]


# pending_questions 底下的分節。不計入「合計還缺 N 項」（那個數字專指
# entry_rules 的閘門），也不會因為沒填而擋掉任何訊號。
EXTRA_SECTIONS = [
    ("existing_rules", "既有規則的語意待確認（不擋訊號）"),
]


def walk_pending(node, path=""):
    """回傳 [(參數路徑, todo文字)]，深度優先、保留 YAML 裡的順序。"""
    if not isinstance(node, dict):
        return []
    if node.get("status") == "pending":
        return [(path, node.get("todo", ""))]
    found = []
    for key, value in node.items():
        found.extend(walk_pending(value, f"{path}.{key}" if path else str(key)))
    return found


def conflict_summary() -> str:
    """衝突紀錄的現況，附在清單最後供一起討論。"""
    if not CONFLICTS_PATH.exists():
        return "目前還沒有紀錄（排程每天收盤後才會寫入，見 sop_rule_conflicts.py）。"
    import csv
    with open(CONFLICTS_PATH, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return "檔案已建立但還沒有案例。"
    lines = [f"已累積 {len(rows)} 筆案例，最近 10 筆：", "",
             "| 日期 | 代號 | 名稱 | 週期 | 收盤 | 平台價位 | 均線 | 斜率 | 當下結論 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows[-10:]:
        level = r.get("platform_held_level") or r.get("second_leg_level") or ""
        lines.append(
            f"| {r.get('data_date','')} | {r.get('code','')} | {r.get('name','')} "
            f"| {r.get('timeframe','')} | {r.get('close','')} | {level} "
            f"| {r.get('ma_col','')} | {r.get('ma_slope','')} | {r.get('conclusion','')} |")
    return "\n".join(lines)


def build_markdown(entry_rules: dict, pending_questions=None) -> str:
    out = [
        "# 要問但丁老師的參數清單",
        "",
        "> 這份檔案由 `export_pending_questions.py` 從 `sop_rules.yaml` 的 "
        "`entry_rules` 與 `pending_questions` 兩個區塊自動生成，**不要手改**——老師回答後請填進 "
        "`sop_rules.yaml`（把該參數的 `value` 填上、移除 `status: pending` "
        "與 `todo`），再重跑一次這支程式。",
        "",
        "規則來源是老師說明的整理，**尚待逐條對原文**。只要底下還有任何一個",
        "參數沒填，對應規則就不產生試單/加碼訊號（Dashboard 會顯示缺哪幾個）。",
        "",
    ]

    total = 0
    for key, title in SECTIONS:
        pending = walk_pending(entry_rules.get(key, {}), key)
        if not pending:
            out += [f"## {title}", "", "✅ 已全數填齊。", ""]
            continue
        total += len(pending)
        out += [f"## {title}（還缺 {len(pending)} 項）", ""]
        for path, todo in pending:
            question = todo.replace("問老師：", "", 1).strip()
            # 區段本身就是參數節點時（例如 ma_projection_bars），path 就等於
            # 區段名、沒有「.」可以切，這時直接拿區段名當標題
            name = path.split(".", 1)[1] if "." in path else path
            out += [f"- **{name}**", f"  - {question}", ""]

    # 兩個來源的 resolved 併在同一節：entry_rules 的（參數閘門那批）跟
    # pending_questions 的（既有規則語意那批），對讀者來說都是「已經問過、
    # 不用再問」，分兩節反而要翻兩個地方。
    all_resolved = list(entry_rules.get("resolved") or []) + \
        list((pending_questions or {}).get("resolved") or [])
    for item in all_resolved:
        if out[-1] != "":
            out.append("")
        if "## 已確認、不用再問的（供對照，避免重複問）" not in out:
            out += ["## 已確認、不用再問的（供對照，避免重複問）", ""]
        out += [
            f"- **{item.get('question', '')}**",
            # 標籤刻意用中性的「答覆」：resolved 裡不是每一筆都來自老師
            # （有使用者自己決定的，source 會註明），寫死「老師說法」會把
            # 使用者的決定誤記成老師講的。來源一律看同一筆的 source。
            f"  - 答覆：{item.get('answer', '')}",
            f"  - 對程式的影響：{item.get('implication', '')}",
            f"  - （{item.get('date', '')}／{item.get('source', '')}）",
            "",
        ]

    out += ["---", "", f"**合計還缺 {total} 項。**", ""]

    for key, title in EXTRA_SECTIONS:
        pending = walk_pending((pending_questions or {}).get(key, {}), key)
        if not pending:
            continue
        out += [f"## {title}（{len(pending)} 項）", "",
                "（這一節是既有規則的語意問題，不擋任何訊號、不計入上面的"
                "合計，但答案可能改掉既有規則的數字或作用方向。）", ""]
        for path, todo in pending:
            question = todo.replace("問老師：", "", 1).strip()
            name = path.split(".", 1)[1] if "." in path else path
            out += [f"- **{name}**", f"  - {question}", ""]

    out += [
        "## 另外要一起確認的：平台優先 vs 均線裁決權",
        "",
        "老師的加碼說明是「均線還往下壓就一律不加碼」，而 SOP 的左側平台",
        "是「底不破不能砍單」。這兩句在「價格守住平台、但均線斜率向下」的",
        "日子會打架。目前程式照老師這段說明讓**均線否決加碼**，並把每個",
        "打架的案例記進 `data/sop_rule_conflicts.csv`，不自行決定優先順序。",
        "",
        conflict_summary(),
        "",
        "要問的是：這類情況應該以平台為準（底不破就可以加碼）還是以均線為準",
        "（均線沒轉向就不加碼）？",
        "",
    ]
    return "\n".join(out) + "\n"


def main() -> None:
    rules = yaml.safe_load(RULES_PATH.read_text(encoding="utf-8"))
    markdown = build_markdown(rules.get("entry_rules", {}),
                               rules.get("pending_questions", {}))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(markdown, encoding="utf-8")
    print(f"已寫出 {OUT_PATH}")


if __name__ == "__main__":
    main()

"""
鎖住 entry_rules.sizing 的加總限制：

    trial_pct + add_pct × max_adds ≤ 帳戶單檔部位上限（max_position_pct）

為什麼要用測試而不是只寫註解：這三個數字是2026-12-10由本repo自己定的
（老師那邊沒有固定配比），而且它們**互相鎖死**——trial_pct 取5%、單檔上限
20%，加碼空間就只剩15%，add_pct 取5%就自動決定 max_adds 只能是3。任何一個
被單獨調大，整組就會超過單檔上限，而那個錯誤在實際下單前不會有人發現。

⚠️ 前提是單檔上限20%（data/paper_trading/accounts.csv 兩個帳戶的
max_position_pct 都是0.2）。trading_rules.yaml 的 account_defaults 預設是
0.10，所以這支測試對「帳本實際值」與「設定檔預設值」分別檢查，並且在預設值
不足時給出明確訊息——那不是bug，是提醒這組數字的前提被改掉了。

用法（在專案資料夾內執行，不需要API）：
    python3 test_entry_sizing_budget.py
"""
from pathlib import Path

import yaml

from sop_decision import RULES

ACCOUNTS_CSV = Path(__file__).parent / "data" / "paper_trading" / "accounts.csv"


def _sizing_total() -> tuple:
    sz = RULES["entry_rules"]["sizing"]
    trial = sz["trial_pct"]["value"]
    add = sz["add_pct"]["value"]
    max_adds = sz["max_adds"]["value"]
    assert None not in (trial, add, max_adds), \
        "三個值都該已經填好（2026-12-10定案）；若又改回pending請同步改這支測試"
    return trial, add, max_adds, trial + add * max_adds


def test_加總不超過帳本實際的單檔上限():
    trial, add, max_adds, total = _sizing_total()
    if not ACCOUNTS_CSV.exists():
        print("⚠️ accounts.csv 不存在（已gitignore），跳過帳本檢查")
        return
    import csv
    with open(ACCOUNTS_CSV, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("is_active", "True") == "True"]
    assert rows, "accounts.csv 裡沒有啟用中的帳戶"
    for r in rows:
        cap = float(r["max_position_pct"])
        assert total <= cap + 1e-9, (
            f"帳戶 {r['account_id']} 的單檔上限 {cap:.0%} 容不下這組配比："
            f"{trial:.0%} + {max_adds}×{add:.0%} = {total:.0%}")
    print(f"✅ {trial:.0%} + {max_adds}×{add:.0%} = {total:.0%}，"
          f"{len(rows)}個啟用帳戶的單檔上限都容得下")


def test_設定檔預設值不足時要講清楚前提():
    """trading_rules.yaml 的預設是0.10，容不下這組20%的配比。這不是bug，是
    提醒：這組數字的前提是帳戶單檔上限20%。這條測試把那個前提寫成可執行的
    斷言——如果哪天有人把預設調成0.20，這條會失敗並提醒回來更新註解。"""
    defaults = yaml.safe_load(
        (Path(__file__).parent / "trading_rules.yaml").read_text(encoding="utf-8"))
    default_cap = defaults["account_defaults"]["max_position_pct"]
    _trial, _add, _max_adds, total = _sizing_total()
    assert default_cap < total, (
        f"trading_rules.yaml 的預設單檔上限已經變成 {default_cap:.0%}、容得下"
        f"{total:.0%} 了——請回去更新 entry_rules.sizing.max_adds 註解裡"
        "「預設0.10會超標一倍」那段說明")
    print(f"✅ 已確認前提：設定檔預設 {default_cap:.0%} 容不下 {total:.0%}，"
          "所以這組數字依賴帳戶設成0.2（註解已標明）")


def test_三個數字都標成repo的決定():
    """老師那邊沒有固定配比，所以這三個值必須標明是自己定的，不能讓後人
    以為是老師給的數字。"""
    raw = (Path(__file__).parent / "sop_rules.yaml").read_text(encoding="utf-8")
    start = raw.index("  sizing:")
    end = raw.index("  ma_naming:", start)
    block = raw[start:end]
    assert block.count("本repo的決定") >= 2, \
        "sizing 區塊該明確標註這些值是repo自己定的（至少trial_pct與max_adds各一處）"
    print("✅ sizing 區塊已標明這些值是repo的決定，不是老師給的數字")


if __name__ == "__main__":
    test_加總不超過帳本實際的單檔上限()
    test_設定檔預設值不足時要講清楚前提()
    test_三個數字都標成repo的決定()
    print()
    print("全部通過。")

"""把 run_paper_backtest.py 的 --max-holdings 掃描輸出整理成對照表。

2026-12-27 新增。45 組（5 檔數 × 3 停損 × 3 滑價）用眼睛看 log 太容易抄錯，
而且當天要比「舊規則 vs 新規則」兩份，手動抄兩次更危險。

用法：
    python3 summarize_holdings_sweep.py 舊.log [新.log]
給兩份就並排輸出差異；給一份就只印那一份。
"""
import re
import sys

HOLDINGS = (4, 6, 8, 12, 16)
STOPS = ("MA5", "MA35", "MA120")
SLIPS = (0.0, 0.1, 0.3)


def parse(path: str) -> dict:
    """回傳 {(stop, slip, hold): {ret, dd, r, win}}。"""
    rows, cur = {}, {}
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.search(r"停損 (\S+)　滑價 ([\d.]+)%", line)
        if m:
            cur = {"stop": m.group(1), "slip": float(m.group(2))}
        m = re.search(r"持股檔數上限 (\d+) 檔", line)
        if m and cur:
            cur["hold"] = int(m.group(1))
        m = re.search(r"勝率 ([\d.]+)%", line)
        if m and cur:
            cur["win"] = float(m.group(1))
        m = re.search(r"平均R倍數 ([-+\d.]+)", line)
        if m and cur:
            cur["r"] = float(m.group(1))
        m = re.search(r"占峰值 ([\d.]+)%", line)
        if m and cur:
            cur["dd"] = float(m.group(1))
        m = re.search(r"帳戶報酬率 ([-+\d.]+)%", line)
        if m and cur:
            cur["ret"] = float(m.group(1))
        if cur.get("ret") is not None and "dd" in cur and "hold" in cur:
            rows[(cur["stop"], cur["slip"], cur["hold"])] = cur
            cur = {}
    return rows


def _table(title: str, rows: dict, field: str, fmt: str, other=None) -> None:
    print(f"\n### {title}")
    print("| 停損 | 滑價 | " + " | ".join(f"{h}檔" for h in HOLDINGS) + " |")
    print("|---|---|" + "---|" * len(HOLDINGS))
    for stop in STOPS:
        for slip in SLIPS:
            cells = []
            for h in HOLDINGS:
                a = rows.get((stop, slip, h))
                if a is None:
                    cells.append("—")
                    continue
                cell = format(a[field], fmt)
                if other is not None:
                    b = other.get((stop, slip, h))
                    cell += f" ({b[field] - a[field]:+.1f})" if b else " (—)"
                cells.append(cell)
            print(f"| {stop} | {slip}% | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    old = parse(sys.argv[1])
    new = parse(sys.argv[2]) if len(sys.argv) > 2 else None
    header = f"舊：{len(old)} 組"
    if new:
        header += f"　新：{len(new)} 組"
    print(header)
    note = "（括號＝新規則 − 舊規則）" if new else ""
    _table("期間報酬 " + note, old, "ret", "+.1f", new)
    _table("最大回撤 " + note, old, "dd", ".1f", new)
    _table("平均R " + note, old, "r", "+.2f", new)

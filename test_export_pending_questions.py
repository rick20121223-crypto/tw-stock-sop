"""export_pending_questions.py 的測試：清單必須等於設定檔裡現在還缺的東西。"""
import export_pending_questions as epq
import sop_decision as sd


def test_清單項數與閘門算出來的缺漏一致():
    """清單要是「現在還缺什麼」的真實快照，不能跟閘門算的不一樣。"""
    rules = epq.yaml.safe_load(epq.RULES_PATH.read_text(encoding="utf-8"))
    entry_rules = rules["entry_rules"]
    exported = {path for path, _todo in epq.walk_pending(entry_rules, "")}
    gated = set(sd.collect_pending_entry_params("trial")) | set(
        sd.collect_pending_entry_params("add_position"))
    assert exported == gated, f"只在清單裡={exported - gated}／只在閘門裡={gated - exported}"


def test_每一項都有問題文字():
    rules = epq.yaml.safe_load(epq.RULES_PATH.read_text(encoding="utf-8"))
    pending = epq.walk_pending(rules["entry_rules"], "")
    assert pending
    for path, todo in pending:
        assert todo.strip(), f"{path} 沒有 todo，導出的清單會是空問題"


def test_markdown含各區段與合計():
    rules = epq.yaml.safe_load(epq.RULES_PATH.read_text(encoding="utf-8"))
    md = epq.build_markdown(rules["entry_rules"])
    for _key, title in epq.SECTIONS:
        assert title in md
    expected = len(epq.walk_pending(rules["entry_rules"], ""))
    assert f"合計還缺 {expected} 項" in md
    assert "問老師：" not in md, "導出時應該把『問老師：』前綴去掉"


def test_每個pending參數都真的出現在導出的清單裡():
    """SECTIONS 漏掉一個區塊時，那區的問題會從清單裡悄悄消失、卻不會報錯
    ——這條就是用來擋那個。新增 entry_rules 區塊時若忘了加進 SECTIONS，
    這裡會失敗。"""
    rules = epq.yaml.safe_load(epq.RULES_PATH.read_text(encoding="utf-8"))
    md = epq.build_markdown(rules["entry_rules"])
    for path, _todo in epq.walk_pending(rules["entry_rules"], ""):
        name = path.split(".", 1)[1] if "." in path else path
        assert f"**{name}**" in md, f"{path} 沒有出現在導出的清單裡（SECTIONS 漏了？）"


def test_已確認事項有列出來():
    """resolved 區塊要印出來，避免把已經問過的題目又帶去問一次。"""
    rules = epq.yaml.safe_load(epq.RULES_PATH.read_text(encoding="utf-8"))
    md = epq.build_markdown(rules["entry_rules"])
    resolved = rules["entry_rules"].get("resolved") or []
    assert resolved, "entry_rules.resolved 不該是空的（已經有兩題確認過了）"
    assert "已確認、不用再問的" in md
    for item in resolved:
        assert item["question"] in md


def test_填齊的區段顯示已完成(tmp_path):
    md = epq.build_markdown({"trial": {"enabled": True}, "add_position": {},
                              "sizing": {}, "ma_naming": {}})
    assert "✅ 已全數填齊。" in md
    assert "合計還缺 0 項" in md


def test_pending_questions_有列出來且不計入合計():
    """pending_questions 是既有規則的語意問題，要出現在清單裡，但不能混進
    「合計還缺N項」——那個數字專指 entry_rules 的閘門（會擋試單/加碼訊號）。
    EXTRA_SECTIONS 漏掉一個分節時，那區的問題會悄悄消失，這條擋那個。"""
    rules = epq.yaml.safe_load(epq.RULES_PATH.read_text(encoding="utf-8"))
    pq = rules["pending_questions"]
    md = epq.build_markdown(rules["entry_rules"], pq)

    entry_total = len(epq.walk_pending(rules["entry_rules"], ""))
    assert f"合計還缺 {entry_total} 項" in md, "pending_questions 被誤算進閘門計數"

    # pending_questions 可以合法地全部結案（2026-12-10就發生了，兩題都答完、
    # existing_rules 變成空的）。空的時候只要驗「沒有被誤算進合計」就夠，
    # 不該硬要求它永遠有題目。
    pending = epq.walk_pending(pq, "")
    for path, todo in pending:
        name = path.split(".", 1)[1] if "." in path else path
        assert f"**{name}**" in md, f"{path} 沒有出現在導出的清單裡（EXTRA_SECTIONS 漏了？）"
        assert todo.strip(), f"{path} 沒有 todo，導出的清單會是空問題"

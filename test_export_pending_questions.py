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
    assert "合計還缺 17 項" in md
    assert "問老師：" not in md, "導出時應該把『問老師：』前綴去掉"


def test_填齊的區段顯示已完成(tmp_path):
    md = epq.build_markdown({"trial": {"enabled": True}, "add_position": {},
                              "sizing": {}, "ma_naming": {}})
    assert "✅ 已全數填齊。" in md
    assert "合計還缺 0 項" in md

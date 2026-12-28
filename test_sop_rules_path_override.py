"""SOP_RULES_PATH：讓回測釘住一份規則設定，不要動到線上的 sop_rules.yaml。

2026-12-27 新增。起因很實際：要跑「舊規則＋強度門檻」的對照，得讓
trial.allow_below_key_ma 與 left_side_platform.priority_over_key_ma 是 false，
但那兩個開關現在在 sop_rules.yaml 裡是 true。

沒有這個覆寫的話只有兩個爛選項：
  (a) 改 yaml → 跑 4 小時 → 改回來：這 4 小時內**線上 Dashboard 與通知信也會
      跟著變成舊行為**，而且中途若忘了改回來就悄悄回退了。
  (b) 改完立刻改回來（賭 import 已經讀完）：有競態，而且事後看 log 無法確認
      那趟到底用了哪一版規則。
釘一份副本就沒有這些問題，而且 log 裡記得下用的是哪個檔。

用法：python3 -m pytest test_sop_rules_path_override.py -q
"""
import importlib
import os

import pytest
import yaml


@pytest.fixture(autouse=True)
def _restore_module():
    """reload 會換掉 RULES、Verdict 等物件，但其他測試檔在 import 時已經拿到
    舊的那份，之後改 RULES 就會改到沒人在讀的物件。測完把原物件放回去。"""
    import sop_decision
    original = dict(vars(sop_decision))
    yield
    vars(sop_decision).clear()
    vars(sop_decision).update(original)


@pytest.fixture
def pinned(tmp_path):
    """複製一份現行規則、把兩個開關關掉，回傳路徑。"""
    import sop_decision
    src = yaml.safe_load(open(sop_decision._RULES_PATH, encoding="utf-8"))
    src["entry_rules"]["trial"]["allow_below_key_ma"] = False
    src["indicators"]["left_side_platform"]["priority_over_key_ma"] = False
    path = tmp_path / "pinned_rules.yaml"
    path.write_text(yaml.safe_dump(src, allow_unicode=True), encoding="utf-8")
    return path


def _reload(monkeypatch, path=None):
    import sop_decision
    if path is None:
        monkeypatch.delenv("SOP_RULES_PATH", raising=False)
    else:
        monkeypatch.setenv("SOP_RULES_PATH", str(path))
    return importlib.reload(sop_decision)


def test_without_the_env_var_it_reads_the_repo_file(monkeypatch):
    sd = _reload(monkeypatch)
    try:
        assert sd._RULES_PATH.name == "sop_rules.yaml"
        assert sd._RULES_PATH.parent == sd.Path(sd.__file__).parent
    finally:
        _reload(monkeypatch)


def test_env_var_pins_a_different_config(monkeypatch, pinned):
    sd = _reload(monkeypatch, pinned)
    try:
        assert sd.RULES["entry_rules"]["trial"]["allow_below_key_ma"] is False
        assert sd.RULES["indicators"]["left_side_platform"]["priority_over_key_ma"] is False
    finally:
        _reload(monkeypatch)


def test_the_repo_file_is_untouched(monkeypatch, pinned):
    """釘住副本時，版控裡那份完全沒有被改到——這就是重點。"""
    _reload(monkeypatch, pinned)
    try:
        live = yaml.safe_load(open("sop_rules.yaml", encoding="utf-8"))
        assert live["entry_rules"]["trial"]["allow_below_key_ma"] is True
        assert live["indicators"]["left_side_platform"]["priority_over_key_ma"] is True
    finally:
        _reload(monkeypatch)


def test_missing_pinned_file_fails_loudly(monkeypatch, tmp_path):
    """路徑打錯時要當場炸，不要靜默退回線上設定——那會讓整趟回測
    以為自己在測 A、其實測的是 B，而且看不出來。"""
    with pytest.raises(FileNotFoundError):
        _reload(monkeypatch, tmp_path / "does_not_exist.yaml")
    _reload(monkeypatch)

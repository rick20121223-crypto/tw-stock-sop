"""回測的情境軸：持股檔數上限要能當軸去掃，而且各軸的輸出檔不可以互相蓋掉。

為什麼掃 max_holdings_count：backtest_2026-12-26.md 量到 `holdings_count` 是中性
股票池的頭號瓶頸（4,130~5,089 次擋下），backtest_2026-12-27.md 又量到光換排序
依據就能差 30 個百分點——既然「排誰進來」這麼敏感，「放幾個進來」很可能同樣敏感，
而 8 這個數字從來沒被掃過。

⚠️ 跟 max_position_pct 的交互作用（排值時要記得）：回測帳戶用的是
trading_rules.yaml account_defaults 的 max_position_pct=0.10，所以**檔數上限 × 10%
就是理論最大曝險**——8 檔＝80%、10 檔＝100%，再往上現金就先綁死了。掃的值要
橫跨「不夠用／剛好／過剩」三個區間才看得出形狀。

檔名那條：_output_tag() 原本只含 mode/universe/停損/滑價/訊號價格，不含排序依據
也不含檔數上限。2026-12-26 加了 --priority-sort-key 之後，momentum 那趟就把
對照組的逐筆 CSV 直接蓋掉了（backtest/output/ 有被 gitignore，沒有版控資料損失，
但本機稽核檔對不起來）。情境軸每多一個，這個坑就大一圈，所以一起修。

用法（在專案資料夾內執行，不需要API）：
    python3 -m pytest test_backtest_scenario_axes.py -q
"""
import inspect

import pytest

import run_paper_backtest as rp
from performance import TRADING_RULES


def _parse(argv):
    """_parse_args() 自己讀 sys.argv，測試要指定 argv 就從它的 parser 繞一下。"""
    import sys
    from unittest import mock
    with mock.patch.object(sys, "argv", ["run_paper_backtest.py"] + argv):
        return rp._parse_args()


def test_max_holdings_defaults_to_none_meaning_use_the_config():
    """不給就是 None＝沿用 trading_rules.yaml 的 8，零行為變更。"""
    args = _parse(["--mode", "long_only"])

    assert args.max_holdings is None


def test_max_holdings_parses_a_comma_separated_axis():
    """跟 --slippage 同一個寫法（逗號分隔多組），不要另發明一種語法。"""
    args = _parse(["--mode", "long_only", "--max-holdings", "4,8,16"])

    assert rp._holdings_axis(args.max_holdings) == [4, 8, 16]


def test_holdings_axis_without_the_flag_is_the_config_default():
    assert rp._holdings_axis(None) == [TRADING_RULES["account_defaults"]["max_holdings_count"]]


@pytest.mark.parametrize("bad", ["0", "-1", "4,0", "abc", "4,,8", ""])
def test_holdings_axis_rejects_nonsense(bad):
    """0 或負數會讓每一天的每一筆都被 holdings_count 擋掉，跑出一張全空的表還
    看起來「成功」。當場炸掉比跑完才發現好。"""
    with pytest.raises((ValueError, SystemExit)):
        rp._holdings_axis(bad)


def test_run_accepts_max_holdings_count_and_defaults_to_none():
    sig = inspect.signature(rp.run)

    assert "max_holdings_count" in sig.parameters
    assert sig.parameters["max_holdings_count"].default is None


# ------------------------------------------------------------------
# 輸出檔名：每一條情境軸都要進 tag，否則不同組會互相蓋掉
# ------------------------------------------------------------------
def _result(**over):
    base = {"mode": "long_only", "universe": "liquidity", "stop_scenario": "MA35",
            "slippage_pct": 0.001, "signal_price": "adjusted",
            "priority_sort_key": "avg_trade_value_20d", "max_holdings_count": 8}
    base.update(over)
    return base


def test_tag_separates_the_two_sort_keys():
    """這就是 2026-12-26 那次互蓋的直接原因。"""
    assert rp._output_tag(_result()) != rp._output_tag(_result(priority_sort_key="momentum_20d"))


def test_tag_separates_the_holdings_axis():
    assert rp._output_tag(_result(max_holdings_count=4)) != rp._output_tag(_result(max_holdings_count=16))


def test_tag_still_separates_the_old_axes():
    """既有三條軸不能因為加新欄位而失效。"""
    plain = rp._output_tag(_result())
    assert plain != rp._output_tag(_result(stop_scenario="MA120"))
    assert plain != rp._output_tag(_result(slippage_pct=0.003))
    assert plain != rp._output_tag(_result(signal_price="raw"))
    assert plain != rp._output_tag(_result(universe="core"))


def test_tag_has_no_path_separators_or_spaces():
    """tag 直接拼進檔名，帶 / 或空白會寫到別的目錄或產生難處理的檔名。"""
    tag = rp._output_tag(_result(priority_sort_key="momentum_20d", max_holdings_count=16))

    assert "/" not in tag and " " not in tag

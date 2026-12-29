"""試單縮小部位（--trial-sizing）：試單買進後，該檔總部位不超過淨值的 trial_pct。"""
from datetime import date
from types import SimpleNamespace

import paper_engine as pe
import run_paper_backtest as rpb
from ledger_store import Account
from sop_decision import RULES

DAY = date(2026, 1, 5)


def _account():
    return Account(account_id="t", label="t", initial_capital=1_000_000.0,
                   max_loss_pct=0.02, max_position_pct=0.10, max_holdings_count=8)


def _row(code="2330", trial=True, stop=90.0):
    return pe.SignalRow(code=code, name="x", signal="買進", close=100.0, stop_loss=stop,
                        avg_trade_value_20d=1e12, momentum_20d=0.1, trial_entry=trial)


def _plan(rows, positions=(), **kwargs):
    return pe.plan_orders(DAY, _account(), 1_000_000.0, 1_000_000.0, list(positions),
                          rows, lot_mode="odd_lot", **kwargs)


def test_trial_buy_is_capped_at_trial_pct():
    assert _plan([_row()], trial_pct=0.05).orders[0].requested_shares == 500


def test_wave_buy_keeps_the_full_cap():
    assert _plan([_row(trial=False)], trial_pct=0.05).orders[0].requested_shares == 1000


def test_default_is_off():
    assert _plan([_row()]).orders[0].requested_shares == 1000


def test_trial_and_wave_on_the_same_day_are_sized_separately():
    plan = _plan([_row("2330"), _row("2317", trial=False)], trial_pct=0.05)
    assert {o.code: o.requested_shares for o in plan.orders} == {"2330": 500, "2317": 1000}


def test_repeated_trial_signals_cannot_stack_past_trial_pct():
    held = SimpleNamespace(code="2330", shares=500)
    plan = _plan([_row()], positions=[held], trial_pct=0.05)
    assert plan.orders == []
    assert plan.skipped[0]["binding_constraint"] == "position_cap"


def test_a_wave_signal_can_still_top_up_a_trial_position():
    held = SimpleNamespace(code="2330", shares=500)
    plan = _plan([_row(trial=False)], positions=[held], trial_pct=0.05)
    assert plan.orders[0].requested_shares == 500


def test_the_risk_limit_still_applies_when_it_is_tighter():
    # 停損距離 60 元：20,000 / 60 = 333 股，比 5% 部位的 500 股更緊
    assert _plan([_row(stop=40.0)], trial_pct=0.05).orders[0].requested_shares == 333


def test_trial_pct_never_loosens_the_account_cap():
    assert _plan([_row()], trial_pct=0.5).orders[0].requested_shares == 1000


def _replay(**kwargs):
    days = ["2026-01-05", "2026-01-06"]
    return rpb._replay(
        days, lambda d: [_row()] if d == days[0] else [],
        lambda code, d: {"open": 100.0, "max": 101.0, "min": 99.0, "close": 100.0,
                         "prev_close": 100.0, "Trading_Volume": 1e7},
        _account(), 1_000_000.0, rpb.COSTS, **kwargs)


def test_replay_passes_the_cap_through_and_defaults_to_off():
    assert _replay()["fills"][0].shares == 1000
    assert _replay(trial_pct=0.05)["fills"][0].shares == 500


def test_the_flag_reads_the_pct_from_the_rules_file(monkeypatch):
    monkeypatch.setattr("sys.argv", ["x"])
    assert rpb._trial_pct(rpb._parse_args().trial_sizing) is None
    monkeypatch.setattr("sys.argv", ["x", "--trial-sizing"])
    assert rpb._trial_pct(rpb._parse_args().trial_sizing) == (
        RULES["entry_rules"]["sizing"]["trial_pct"]["value"])


def test_output_tag_separates_sized_runs():
    r = {"mode": "m", "universe": "u", "stop_scenario": "MA5", "slippage_pct": 0.0,
         "signal_price": "adjusted", "priority_sort_key": "k", "max_holdings_count": 8}
    assert rpb._output_tag({**r, "trial_pct": None}) == rpb._output_tag(r)
    assert rpb._output_tag({**r, "trial_pct": 0.05}) == rpb._output_tag(r) + "_trialpct0.05"

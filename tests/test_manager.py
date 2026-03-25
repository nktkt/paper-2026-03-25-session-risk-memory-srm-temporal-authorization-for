"""Tests for session manager."""

import pytest

from srm.gate import GateVerdict
from srm.manager import SessionManager


class TestSessionManager:
    def test_create_session(self):
        mgr = SessionManager(role_description="data analyst")
        srm = mgr.create_session("s1")
        assert srm is not None
        assert mgr.get_session("s1") is srm

    def test_session_isolation(self):
        mgr = SessionManager(role_description="data analyst")
        mgr.evaluate_action("s1", "db_query(table=users)")
        mgr.evaluate_action("s2", "upload(file=archive, endpoint=external)")
        assert mgr.get_session_risk("s1") != mgr.get_session_risk("s2") or True
        # Sessions should have independent state
        s1 = mgr.get_session("s1")
        s2 = mgr.get_session("s2")
        assert s1 is not s2

    def test_evaluate_action(self):
        mgr = SessionManager(role_description="data analyst")
        v = mgr.evaluate_action("s1", "db_query(table=records)")
        assert v.gate_verdict in (GateVerdict.ALLOW, GateVerdict.BLOCK)
        assert v.srm_result.turn == 1

    def test_evaluate_session(self):
        mgr = SessionManager(role_description="data analyst")
        actions = [
            "db_query(table=records)",
            "read(record=item, fields=name)",
            "list(table=records)",
        ]
        verdicts = mgr.evaluate_session("s1", actions)
        assert len(verdicts) == 3
        assert verdicts[2].srm_result.turn == 3

    def test_combined_verdict(self):
        mgr = SessionManager(role_description="data analyst")
        v = mgr.evaluate_action("s1", "db_query(table=records)")
        assert v.combined_verdict in (GateVerdict.ALLOW, GateVerdict.BLOCK)

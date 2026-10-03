"""Tests for research reporting provenance and data integrity."""

from __future__ import annotations

from mochi.reporting.provenance import ProvenanceVerifier


def test_mvp_06a_report_provenance():
    """Verify headline numbers in mvp-0.6a-evaluation-repair.md match authoritative JSONs."""
    verified = ProvenanceVerifier.verify_mvp_06a()
    assert len(verified) >= 15


def test_mvp_07_report_provenance():
    """Verify headline numbers in mvp-0.7-online-experience.md match authoritative JSONs."""
    verified = ProvenanceVerifier.verify_mvp_07()
    assert len(verified) >= 10


def test_mvp_07a_report_provenance():
    """Verify headline numbers in mvp-0.7a-learned-mochling.md match authoritative JSONs."""
    verified = ProvenanceVerifier.verify_mvp_07a()
    assert len(verified) >= 4


def test_mvp_07b_report_provenance():
    """Verify headline numbers in mvp-0.7b-working-state-exploration.md match authoritative JSONs."""
    verified = ProvenanceVerifier.verify_mvp_07b()
    assert len(verified) >= 6


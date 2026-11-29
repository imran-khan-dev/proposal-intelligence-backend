"""Focused tests for app.core.migration.run_alembic_upgrade().

These tests verify that Alembic x-arguments are correctly forwarded and
validated, especially for migration 011 which requires explicit
consolidation mode selection.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from app.core.migration import run_alembic_upgrade


class TestRunAlembicUpgradeXArgsForwarding:
    """Test that x_args are forwarded as -x flags before 'upgrade'."""

    @patch("app.core.migration.subprocess.run")
    def test_no_x_args_preserves_existing_behavior(self, mock_run):
        """No x_args → command is just ['alembic', 'upgrade', revision]."""
        mock_run.return_value = MagicMock(returncode=0, stdout="ok", stderr="")

        result = run_alembic_upgrade("head")

        assert result is True
        mock_run.assert_called_once()
        cmd = mock_run.call_args[0][0]
        assert cmd == ["alembic", "upgrade", "head"]
        assert "-x" not in cmd

    @patch("app.core.migration.subprocess.run")
    def test_mode_b_x_args_forwarded(self, mock_run):
        """Mode B → -x consolidation_mode=B is forwarded."""
        mock_run.return_value = MagicMock(returncode=0, stdout="ok", stderr="")

        result = run_alembic_upgrade(
            "head", x_args=["consolidation_mode=B"]
        )

        assert result is True
        cmd = mock_run.call_args[0][0]
        assert "-x" in cmd
        assert "consolidation_mode=B" in cmd
        # -x must appear before 'upgrade'
        upgrade_idx = cmd.index("upgrade")
        x_idx = cmd.index("-x")
        assert x_idx < upgrade_idx

    @patch("app.core.migration.subprocess.run")
    def test_mode_a_with_confirm_x_args_forwarded(self, mock_run):
        """Mode A + confirm → both -x flags forwarded."""
        mock_run.return_value = MagicMock(returncode=0, stdout="ok", stderr="")

        result = run_alembic_upgrade(
            "head",
            x_args=["consolidation_mode=A", "consolidation_confirm=yes"],
        )

        assert result is True
        cmd = mock_run.call_args[0][0]
        assert "-x" in cmd
        assert "consolidation_mode=A" in cmd
        assert "consolidation_confirm=yes" in cmd
        # Both -x flags must appear before 'upgrade'
        upgrade_idx = cmd.index("upgrade")
        x_indices = [i for i, c in enumerate(cmd) if c == "-x"]
        assert all(i < upgrade_idx for i in x_indices)

    @patch("app.core.migration.subprocess.run")
    def test_revision_argument_appended_after_x_args(self, mock_run):
        """Revision is appended after x-args."""
        mock_run.return_value = MagicMock(returncode=0, stdout="ok", stderr="")

        result = run_alembic_upgrade(
            "010", x_args=["consolidation_mode=B"]
        )

        assert result is True
        cmd = mock_run.call_args[0][0]
        assert cmd[-2:] == ["upgrade", "010"]


class TestRunAlembicUpgradeValidation:
    """Test that invalid x_args are rejected before running Alembic."""

    def test_missing_consolidation_mode_returns_false(self):
        """No consolidation_mode → returns False without calling subprocess."""
        with patch("app.core.migration.subprocess.run") as mock_run:
            result = run_alembic_upgrade("head", x_args=[])
            assert result is False
            mock_run.assert_not_called()

    def test_invalid_consolidation_mode_returns_false(self):
        """Invalid mode (e.g. 'C') → returns False."""
        with patch("app.core.migration.subprocess.run") as mock_run:
            result = run_alembic_upgrade(
                "head", x_args=["consolidation_mode=C"]
            )
            assert result is False
            mock_run.assert_not_called()

    def test_mode_a_without_confirm_returns_false(self):
        """Mode A without confirmation → returns False."""
        with patch("app.core.migration.subprocess.run") as mock_run:
            result = run_alembic_upgrade(
                "head", x_args=["consolidation_mode=A"]
            )
            assert result is False
            mock_run.assert_not_called()

    def test_mode_a_with_confirm_no_returns_false(self):
        """Mode A with consolidation_confirm=no → returns False."""
        with patch("app.core.migration.subprocess.run") as mock_run:
            result = run_alembic_upgrade(
                "head",
                x_args=["consolidation_mode=A", "consolidation_confirm=no"],
            )
            assert result is False
            mock_run.assert_not_called()

    def test_mode_a_with_confirm_yes_succeeds_validation(self):
        """Mode A with consolidation_confirm=yes passes validation."""
        with patch("app.core.migration.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout="ok", stderr="")
            result = run_alembic_upgrade(
                "head",
                x_args=["consolidation_mode=A", "consolidation_confirm=yes"],
            )
            assert result is True
            mock_run.assert_called_once()

    def test_x_args_without_equals_ignored(self, monkeypatch):
        """x-args without '=' are skipped during validation."""
        with patch("app.core.migration.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout="ok", stderr="")
            # "consolidation_mode" without "=" has no value, so mode is None
            result = run_alembic_upgrade("head", x_args=["consolidation_mode"])
            assert result is False
            mock_run.assert_not_called()


class TestRunAlembicUpgradeRuntimeFailure:
    """Test that subprocess failures are handled gracefully."""

    @patch("app.core.migration.subprocess.run")
    def test_nonzero_returncode_returns_false(self, mock_run):
        """Alembic returns non-zero → returns False."""
        mock_run.return_value = MagicMock(
            returncode=1, stdout="", stderr="some error"
        )

        result = run_alembic_upgrade("head")

        assert result is False

    @patch("app.core.migration.subprocess.run")
    def test_timeout_returns_false(self, mock_run):
        """Subprocess timeout → returns False."""
        import subprocess

        mock_run.side_effect = subprocess.TimeoutExpired("alembic", 60)

        result = run_alembic_upgrade("head")

        assert result is False

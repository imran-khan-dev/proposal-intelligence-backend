"""Database migration utilities."""

import os
import subprocess
from typing import Optional


def _build_alembic_cmd(revision: str, x_args: list[str] | None) -> list[str]:
    """Build an alembic upgrade command, inserting -x flags before the upgrade verb.

    Args:
        revision: Target revision (default: "head" for latest).
        x_args: Optional list of ``"key=value"`` strings forwarded as
            ``-x key=value`` to Alembic.

    Returns:
        The command argument list suitable for ``subprocess.run``.
    """
    cmd: list[str] = ["alembic"]
    if x_args:
        for arg in x_args:
            cmd.extend(["-x", arg])
    cmd.extend(["upgrade", revision])
    return cmd


def _validate_x_args_for_migration_011(x_args: list[str] | None) -> None:
    """Validate x-arguments required by migration 011 consolidation.

    Raises:
        ValueError: If ``consolidation_mode`` is missing or invalid, or if
            Mode A is selected without ``consolidation_confirm=yes``.
    """
    if x_args is None:
        return

    mode = None
    confirm = None
    for arg in x_args:
        if "=" not in arg:
            continue
        key, _, value = arg.partition("=")
        key = key.strip()
        value = value.strip()
        if key == "consolidation_mode":
            mode = value
        elif key == "consolidation_confirm":
            confirm = value

    if mode not in ("A", "B"):
        raise ValueError(
            "Migration 011 requires -x consolidation_mode=A or "
            "-x consolidation_mode=B. Mode A additionally requires "
            "-x consolidation_confirm=yes. Never silently choose a mode."
        )

    if mode == "A" and confirm != "yes":
        raise ValueError(
            "Mode A requires -x consolidation_confirm=yes to explicitly "
            "confirm that all legacy workspace data may be consolidated "
            "into a single workspace."
        )


def run_alembic_upgrade(
    revision: str = "head",
    x_args: list[str] | None = None,
) -> bool:
    """Run Alembic upgrade to the specified revision.

    Args:
        revision: Target revision (default: "head" for latest).
        x_args: Optional list of ``"key=value"`` strings forwarded as
            ``-x key=value`` to Alembic. Migration 011 requires
            explicit ``consolidation_mode=A|B`` (and
            ``consolidation_confirm=yes`` for Mode A); never silently
            chooses a mode.

    Returns:
        True if successful, False otherwise.
    """
    try:
        _validate_x_args_for_migration_011(x_args)

        # Set up environment
        env = os.environ.copy()
        backend_dir = os.path.dirname(os.path.dirname(__file__))
        env["PYTHONPATH"] = backend_dir + os.pathsep + env.get("PYTHONPATH", "")

        cmd = _build_alembic_cmd(revision, x_args)

        result = subprocess.run(
            cmd,
            cwd=backend_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )

        if result.returncode != 0:
            print(f"Alembic upgrade failed: {result.stderr}")
            return False

        print(f"Alembic upgrade successful: {result.stdout}")
        return True

    except ValueError as exc:
        print(f"Alembic upgrade validation error: {exc}")
        return False
    except subprocess.TimeoutExpired:
        print("Alembic upgrade timed out")
        return False
    except Exception as exc:
        print(f"Alembic upgrade error: {exc}")
        return False


def run_alembic_downgrade(revision: str = "-1") -> bool:
    """Run Alembic downgrade to the specified revision.

    Args:
        revision: Target revision (default: "-1" for previous)

    Returns:
        True if successful, False otherwise
    """
    try:
        env = os.environ.copy()
        backend_dir = os.path.dirname(os.path.dirname(__file__))
        env["PYTHONPATH"] = backend_dir + os.pathsep + env.get("PYTHONPATH", "")

        result = subprocess.run(
            ["alembic", "downgrade", revision],
            cwd=backend_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )

        if result.returncode != 0:
            print(f"Alembic downgrade failed: {result.stderr}")
            return False

        print(f"Alembic downgrade successful: {result.stdout}")
        return True

    except subprocess.TimeoutExpired:
        print("Alembic downgrade timed out")
        return False
    except Exception as exc:
        print(f"Alembic downgrade error: {exc}")
        return False


def get_current_revision() -> Optional[str]:
    """Get the current Alembic revision."""
    try:
        env = os.environ.copy()
        backend_dir = os.path.dirname(os.path.dirname(__file__))
        env["PYTHONPATH"] = backend_dir + os.pathsep + env.get("PYTHONPATH", "")

        result = subprocess.run(
            ["alembic", "current"],
            cwd=backend_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )

        if result.returncode != 0:
            return None

        return result.stdout.strip()

    except Exception:
        return None

import secrets

import pytest

from src.api.identity import authenticate
from scripts.first_account import register


def test_local_bootstrap(tmp_path, monkeypatch):
    monkeypatch.setenv("JANE_CASE_DB", str(tmp_path / "local.db"))
    password = secrets.token_urlsafe()
    with pytest.raises(ValueError, match="match"):
        register("operator", password, "different")
    with pytest.raises(ValueError, match="15"):
        register("operator", "short", "short")
    register("operator", password, password)
    _, user = authenticate("operator", password)
    assert (user.role, user.tenant) == ("admin", "legacy")
    with pytest.raises(ValueError, match="already exists"):
        register("second", password, password)

"""A session may only use a shipped configuration: the name comes from the API caller."""

import pytest
from pydantic import ValidationError

from api.models.schemas import SessionCreateRequest
from api.services.session_manager import SimulationSession


@pytest.mark.parametrize("name", [None, "config/default.yaml"])
def test_shipped_configuration_is_accepted(name):
    assert SessionCreateRequest(config_path=name).config_path == name


@pytest.mark.parametrize(
    "name",
    [
        ".env",
        "docker-compose.yml",
        "config/../.env",
        "config/%2e%2e/.env",
        "/etc/passwd",
        "C:\\Windows\\win.ini",
        "config/*.yaml",
        "config/missing.yaml",
        "",
    ],
)
def test_any_other_file_is_refused(name):
    with pytest.raises(ValidationError):
        SessionCreateRequest(config_path=name)


def test_session_itself_refuses_other_files():
    with pytest.raises(ValueError, match="Unknown configuration"):
        SimulationSession("s", {"config_path": "docker-compose.yml"}, "u")

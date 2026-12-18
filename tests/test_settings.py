import pytest
from pydantic import ValidationError

from evidence_assistant.settings import Settings


def test_api_keys_support_workspace_tokens():
    settings = Settings(_env_file=None, api_keys="team-a:first,team-b:second")

    assert settings.api_keys == "team-a:first,team-b:second"


@pytest.mark.parametrize("value", ["invalid", "team:", ":secret", "team:secret,"])
def test_api_keys_reject_malformed_entries(value):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, api_keys=value)

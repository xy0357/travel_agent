"""Validation diagnostics must not render credential fields."""

import pytest

from agent.config import Settings


@pytest.mark.parametrize("field", ["llm_api_key", "amap_api_key", "amap_js_api_key", "amap_js_security_code"])
def test_credential_fields_are_excluded_from_settings_repr(field):
    assert Settings.model_fields[field].repr is False

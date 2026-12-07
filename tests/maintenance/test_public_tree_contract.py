"""Location-only scanning covers historical private files and realistic public leaks."""

import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

from scripts.maintenance.check_public_tree import scan_history, scan_text


def _git(root, *args):
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, encoding="utf-8")


@pytest.mark.parametrize("name", [".env.production", ".env.local", "config/.env.production", "data/private.bin", "runs/history.json"])
def test_history_reports_private_files_by_name_without_reading_their_values(tmp_path, monkeypatch, name):
    _git(tmp_path, "init", "-q")
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"private-fixture\xff")
    _git(tmp_path, "add", "-f", name)
    _git(tmp_path, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.com", "commit", "-qm", "fixture")
    _git(tmp_path, "rm", "-q", name)
    _git(tmp_path, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.com", "commit", "-qm", "remove")

    popen = subprocess.Popen

    def no_content_reader(args, **kwargs):
        if "--batch" in args:
            raise AssertionError("Private blobs must be classified without reading contents")
        return popen(args, **kwargs)

    monkeypatch.setattr("scripts.maintenance.check_public_tree.subprocess.Popen", no_content_reader)
    checked, findings = scan_history(tmp_path)
    assert checked == 0
    assert [(row.path, row.line, row.category) for row in findings] == [(name, 0, "private-file-in-history")]
    assert findings[0].object_id
    assert "private-fixture" not in json.dumps([asdict(row) for row in findings])


def test_history_scans_public_environment_templates_for_embedded_credentials(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / ".env.example").write_text("API_KEY=" + "ab12" * 10, encoding="utf-8")  # public-scan: synthetic-fixture
    _git(tmp_path, "add", "-f", ".env.example")
    _git(tmp_path, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.com", "commit", "-qm", "fixture")
    checked, findings = scan_history(tmp_path)
    assert checked == 1
    assert [(row.path, row.category) for row in findings] == [(".env.example", "credential-shaped-value")]


@pytest.mark.parametrize("field,value", [
    ("password", "p4ss" + "w0rd!"),
    ("access_token", "ab12" * 10),
    ("refresh_token", "cd34" * 10),
    ("authorization", "Bearer " + "ef56" * 10),
    ("cookie", "session=" + "1234abcd" * 4),
])
@pytest.mark.parametrize("style", ["json", "yaml", "env"])
def test_structured_credentials_are_reported_without_revealing_values(field, value, style):
    content = json.dumps({field: value}) if style == "json" else f'{field}: "{value}"' if style == "yaml" else f"{field.upper()}={value}"
    findings = scan_text("tests/security/test_example.py", content)
    assert [row.category for row in findings] == ["credential-shaped-value"]
    assert value not in json.dumps([asdict(row) for row in findings])


@pytest.mark.parametrize("field", ["OPENAI_API_KEY", "AMAP_JS_SECURITY_CODE", "token", "xsec_token", "private_key", "pwd", "CUSTOM_PROVIDER_ACCESS_TOKEN", "service-password", "AMAP_API_KEY"])
@pytest.mark.parametrize("style", ["json", "yaml", "env"])
def test_prefixed_and_additional_credential_fields_are_detected(field, style):
    value = "opaque-credential-" + "0123456789"
    content = json.dumps({field: value}) if style == "json" else f'{field}: "{value}"' if style == "yaml" else f"{field}={value}"
    findings = scan_text("config.json", content)
    assert [row.category for row in findings] == ["credential-shaped-value"]
    assert value not in json.dumps([asdict(row) for row in findings])


@pytest.mark.parametrize("field", ["cached_tokens", "prompt_tokens", "token_count", "token_budget", "password_length", "api_key_count", "monkey", "keyframes", "storage_key", "idempotency_key"])
def test_credential_field_matching_does_not_capture_usage_counts_or_substrings(field):
    assert scan_text("config.json", json.dumps({field: 42})) == []


@pytest.mark.parametrize("content", [
    'assert config.ollama_api_key == expected_key',
    'token = await client.post("/oauth/token")',
    '{"undo_token": restored["undo_token"]}',
    '{"undo_token": undo_token}',
])
def test_comparisons_and_dynamic_code_references_are_not_embedded_credentials(content):
    assert scan_text("agent/source.py", content) == []


@pytest.mark.parametrize("value", ["gho_" + "a" * 36, "glpat-" + "b" * 24, "AKIA" + "C" * 16, "xoxb-" + "123456789012-123456789012-" + "d" * 24])
def test_additional_provider_credentials_are_detected(value):
    assert [row.category for row in scan_text("config.txt", value)] == ["credential-shaped-value"]


@pytest.mark.parametrize("value,category", [
    ("private-person" + "@mail-service.com", "personal-email"),
    ("137" + "24681357", "personal-phone"),
    ("320102" + "19920304" + "1234", "personal-id"),
])
def test_personal_values_in_test_files_are_detected(value, category):
    findings = scan_text("tests/test_example.py", f"test example fixture: {value}")
    assert [row.category for row in findings] == [category]
    assert value not in json.dumps([asdict(row) for row in findings])


@pytest.mark.parametrize("content", [
    'password: "fixture-only-password"',
    'API_KEY=${PROVIDER_API_KEY}',
    'access_token: "<your-token>"',
    'authorization: "Bearer example-token"',
    'password: ""',
    'password: null',
    'fixture@example.com 13800138000',
    'contact@example.org user@service.invalid',
])
def test_explicit_synthetic_examples_are_safe_in_any_public_path(content):
    assert scan_text("README.md", content) == []


def test_test_word_inside_an_opaque_credential_does_not_suppress_it():
    value = "ghp_" + "a" * 14 + "test" + "b" * 18
    assert [row.category for row in scan_text("test_fixture.py", value)] == ["credential-shaped-value"]


def test_only_explicit_lexical_comments_on_python_test_lines_mark_synthetic_fixtures():
    value = "ab12" * 10
    marker = "# public-scan: synthetic-fixture"
    code = f'password = "{value}"'
    assert scan_text("tests/test_config.py", code + "  " + marker) == []
    assert scan_text("tests/test_config.py", code)[0].category == "credential-shaped-value"
    assert scan_text("agent/config.py", code + "  " + marker)[0].category == "credential-shaped-value"
    assert scan_text("tests/config.yaml", code + "  " + marker)[0].category == "credential-shaped-value"
    assert scan_text("tests/test_config.py", f'password = "{value} {marker}"')[0].category == "credential-shaped-value"
    assert scan_text("tests/test_config.py", '"""\n' + code + "  " + marker + '\n"""')[0].category == "credential-shaped-value"


@pytest.mark.parametrize("path,content", [
    ("config.env", "PASSWORD=" + "secret"),  # public-scan: synthetic-fixture
    ("config.yaml", "password: " + "password"),  # public-scan: synthetic-fixture
    ("config.json", '{"password": "' + "1.2.3" + '"}'),  # public-scan: synthetic-fixture
    ("package.json", '{"password": "' + "1.2.3" + '"}'),  # public-scan: synthetic-fixture
])
def test_ordinary_passwords_are_not_mistaken_for_code_references_or_dependency_versions(path, content):
    assert [row.category for row in scan_text(path, content)] == ["credential-shaped-value"]


@pytest.mark.parametrize("path,content", [
    ("package-lock.json", '{"cookie": "^0.7.1", "tough-cookie": "^4.1.0"}'),  # public-scan: synthetic-fixture
    ("config.yaml", 'Authorization: Bearer ${PROVIDER_KEY}'),
    ("source.py", 'headers = {"Authorization": f"Bearer {access_token}"}'),
    ("source.py", 'provider = create(api_key=key)'),
    ("source.ts", 'function create(apiKey: string): void {}'),
    ("config.yaml", 'args: ["rednote-mcp@0.2.3"]'),
    ("LICENSE.txt", 'Copyright (C) Public Author <author' + '@public-project.org>'),
    ("credits.json", 'https://commons.wikimedia.org/wiki/File:River_(' + "137" + "24681357" + ').jpg'),
])
def test_dependency_versions_templates_and_license_attributions_are_not_private_values(path, content):
    assert scan_text(path, content) == []


def test_offline_ci_fetches_full_history_and_scans_it():
    path = Path(__file__).resolve().parents[2] / ".github/workflows/ci.yml"
    job = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]["offline-quality-gate"]
    checkout = next(step for step in job["steps"] if step.get("uses", "").startswith("actions/checkout@"))
    assert checkout.get("with", {}).get("fetch-depth") == 0
    scan = next(step["run"] for step in job["steps"] if "scripts.maintenance.check_public_tree" in step.get("run", ""))
    assert "--history" in scan.split()

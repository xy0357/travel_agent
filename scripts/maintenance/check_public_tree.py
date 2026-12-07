"""Read-only checks for private data in the public working tree or Git history.

Findings contain locations and categories only, never matching secret values.
Ignored local configuration and runtime files are not read in working-tree mode.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import tokenize
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEXT_EXTENSIONS = frozenset({
    ".py", ".md", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".ini",
    ".txt", ".ps1", ".sh", ".cjs", ".mjs", ".js", ".ts", ".tsx", ".html",
    ".spec", ".css", ".sql",
})


def _is_scannable_text_path(path: Path) -> bool:
    return (
        path.suffix in TEXT_EXTENSIONS
        or path.name in {".env.example", "Dockerfile"}
        or path.name.startswith("Dockerfile.")
    )
PRIVATE_ROOTS = frozenset({
    "data", "runs", "artifacts", "backups", "output", ".cache", ".venv", ".venv-desktop",
    "dist", "build", "node_modules",
})
HOME_PATH = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+([^\\/\s\"'<>{}]+)", re.IGNORECASE)
TAILNET = re.compile(r"\b(?:[a-z0-9-]+\.)+ts\.net\b", re.IGNORECASE)
SECRET = re.compile(
    r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|"
    r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|"
    r"sk-[A-Za-z0-9_-]{24,}|glpat-[A-Za-z0-9_-]{20,}|AKIA[A-Z0-9]{16}|"
    r"xox[baprs]-[A-Za-z0-9-]{24,})\b"
)
_CREDENTIAL_FIELD = (
    r"(?:[a-z][a-z0-9]*[_-])*(?:api[_-]?key|access[_-]?token|refresh[_-]?token|xsec[_-]?token|token|"
    r"password|passwd|pwd|secret|client[_-]?secret|private[_-]?key|security[_-]?code|authorization|cookie|set-cookie)"
)
CREDENTIAL_ASSIGNMENT = re.compile(
    r"(?<![\w-])(?:[\"']?" + _CREDENTIAL_FIELD + r"[\"']?)\s*(?::|=(?!=))\s*"
    r'''(?:"(?P<double>(?:\\.|[^"\\])*)"|'(?P<single>(?:\\.|[^'\\])*)'|(?P<plain>Bearer\s+(?:\$\{[^}]*\}|[A-Za-z0-9._~+/-]+=*)|\$\{[^}]*\}|[^\s,;)}\]"']+))''',
    re.IGNORECASE,
)
EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@([\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,})(?![\w.-])")
PHONE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
ID_CARD = re.compile(r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)")
EXAMPLE_PHONES = frozenset({"13800138000", "13900139000"})
EXAMPLE_USERS = frozenset({"test", "example", "user", "username", "alice", "bob", "public", "default"})
EXAMPLE_TAILNETS = frozenset({"workstation.ts.net", "example.ts.net", "device.example.ts.net"})
SYNTHETIC_TOKEN = re.compile(r"^(?:(?:sk|gh[pousr]|glpat)[_-])?(?:test|fake|fixture|example|synthetic|placeholder|redacted|demo|sample|your)(?:[-_:.]|$)", re.IGNORECASE)


def _synthetic_credential(value: str) -> bool:
    value = re.sub(r"^Bearer\s+", "", value.strip(), flags=re.IGNORECASE)
    return (
        not value or value.casefold() in {"null", "none", "false", "true", "***", "...", "bearer", "changeme", "replace-me"}
        or value.startswith(("${", "<", "{", "["))
        or SYNTHETIC_TOKEN.search(value) is not None
    )


def _private_path(name: str) -> bool:
    path = Path(name)
    return (
        path.name == ".env"
        or path.name.startswith(".env.") and not path.name.endswith(".example")
        or path.parts[0] in PRIVATE_ROOTS or "node_modules" in path.parts
    )


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    category: str
    object_id: str | None = None


def scan_text(path: str, content: str) -> list[Finding]:
    findings = []
    synthetic_lines = set()
    source_path = Path(path)
    if source_path.parts[0] == "tests" and source_path.name.startswith("test_") and source_path.suffix == ".py":
        try:
            for token in tokenize.generate_tokens(io.StringIO(content).readline):
                if token.type == tokenize.COMMENT and token.string.strip() == "# public-scan: synthetic-fixture":
                    synthetic_lines.add(token.start[0])
        except (tokenize.TokenError, IndentationError):
            pass
    for number, line in enumerate(content.splitlines(), 1):
        if number in synthetic_lines:
            continue
        if any(match.group(1).casefold() not in EXAMPLE_USERS for match in HOME_PATH.finditer(line)):
            findings.append(Finding(path, number, "personal-home-path"))
        if any(match.group().casefold() not in EXAMPLE_TAILNETS for match in TAILNET.finditer(line)):
            findings.append(Finding(path, number, "private-tailnet-domain"))
        credentials = [match.group() for match in SECRET.finditer(line)]
        for match in CREDENTIAL_ASSIGNMENT.finditer(line):
            value = next(value for value in match.groups() if value is not None)
            # Unquoted code expressions are not embedded credential literals.
            if (source_path.suffix in {".py", ".spec", ".ts", ".tsx", ".js", ".cjs", ".mjs"}
                and match.group("plain") is not None
                and (re.match(r"[A-Za-z_$][\w$]*(?:\.|\(|\[)", value)
                     or value.isidentifier() and not any(char.isdigit() for char in value))):
                continue
            if (source_path.name in {"package.json", "package-lock.json"}
                and re.match(r"[\"']?(?:[a-z][a-z0-9]*-)*cookie[\"']?\s*:", match.group(), re.IGNORECASE)
                and re.fullmatch(r"[~^]?\d+(?:\.\d+){1,2}(?:[-+][\w.-]+)?", value)):
                continue
            credentials.append(value)
        if any(not _synthetic_credential(value) for value in credentials):
            findings.append(Finding(path, number, "credential-shaped-value"))
        license_attribution = "license" in Path(path).name.casefold() and line.lstrip().casefold().startswith("copyright")
        if not license_attribution and any(not (match.group(1).casefold() in {"example.com", "example.org", "example.net"}
                   or match.group(1).casefold().endswith((".test", ".invalid", ".localhost")))
               for match in EMAIL.finditer(line)):
            findings.append(Finding(path, number, "personal-email"))
        attribution_line = re.sub(r"https://commons\.wikimedia\.org/wiki/File:[^\s\"'<>]+", "", line)
        if any(match.group() not in EXAMPLE_PHONES for match in PHONE.finditer(attribution_line)):
            findings.append(Finding(path, number, "personal-phone"))
        if ID_CARD.search(line):
            findings.append(Finding(path, number, "personal-id"))
    return findings


def public_paths(root: Path) -> list[str]:
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root, check=True, capture_output=True,
    )
    return sorted({name for name in result.stdout.decode("utf-8").split("\0") if name})


def scan_working_tree(root: Path) -> tuple[int, list[Finding]]:
    findings = []
    checked = 0
    for name in public_paths(root):
        path = root / name
        if not path.is_file():
            continue
        if _private_path(name):
            findings.append(Finding(name, 0, "private-file-in-public-tree"))
            continue
        if not _is_scannable_text_path(path):
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            findings.append(Finding(name, 0, "non-utf8-text"))
            continue
        checked += 1
        findings.extend(scan_text(name, content))
    return checked, findings


def scan_history(root: Path) -> tuple[int, list[Finding]]:
    result = subprocess.run(
        ["git", "-c", "core.quotePath=false", "rev-list", "--objects", "--all"],
        cwd=root, check=True, capture_output=True, encoding="utf-8",
    )
    objects = {}
    for line in result.stdout.splitlines():
        object_id, _, name = line.partition(" ")
        if name and (_private_path(name) or _is_scannable_text_path(Path(name))):
            objects.setdefault(object_id, name)
    types = subprocess.run(
        ["git", "cat-file", "--batch-check=%(objectname) %(objecttype)"], cwd=root,
        input="".join(object_id + "\n" for object_id in objects),
        check=True, capture_output=True, encoding="utf-8",
    )
    blobs = {row.split()[0] for row in types.stdout.splitlines() if row.endswith(" blob")}
    findings = [Finding(name, 0, "private-file-in-history", object_id)
                for object_id, name in objects.items() if object_id in blobs and _private_path(name)]
    objects = {object_id: name for object_id, name in objects.items()
               if object_id in blobs and not _private_path(name)}
    if not objects:
        return 0, findings
    # A batch process avoids one Git process per historical text object.
    process = subprocess.Popen(
        ["git", "cat-file", "--batch"], cwd=root,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    assert process.stdin is not None and process.stdout is not None
    checked = 0
    try:
        for object_id, name in objects.items():
            process.stdin.write((object_id + "\n").encode("ascii"))
            process.stdin.flush()
            header = process.stdout.readline().decode("ascii").split()
            if len(header) != 3:
                raise RuntimeError("Invalid Git object response")
            content = process.stdout.read(int(header[2]))
            process.stdout.read(1)
            if header[1] != "blob":
                continue
            try:
                text = content.decode("utf-8")
            except UnicodeDecodeError:
                continue
            checked += 1
            findings.extend(Finding(row.path, row.line, row.category, object_id)
                            for row in scan_text(name, text))
    finally:
        process.stdin.close()
        process.wait(timeout=30)
    return checked, findings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", action="store_true", help="Also inspect historical Git text blobs")
    parser.add_argument("--output", type=Path, help="Save location-only JSON findings")
    args = parser.parse_args()
    checked, findings = scan_working_tree(ROOT)
    result = {"scope": "working-tree", "checked_text_files": checked,
              "findings": [asdict(row) for row in findings]}
    if args.history:
        history_checked, history = scan_history(ROOT)
        result["history"] = {"checked_text_objects": history_checked,
                             "findings": [asdict(row) for row in history]}
        findings.extend(history)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Working tree: {checked} text files, {len(result['findings'])} finding(s)")
    if args.history:
        print(f"History: {result['history']['checked_text_objects']} text objects, "
              f"{len(result['history']['findings'])} finding(s)")
    for row in findings[:30]:
        print(f"{row.path}:{row.line}: {row.category}")
    if len(findings) > 30:
        print(f"{len(findings) - 30} additional location-only finding(s); use --output for the full list")
    return int(bool(findings))


if __name__ == "__main__":
    raise SystemExit(main())

"""Check module-qualified exports, signatures and trace event names against Git.

This static check does not prove runtime patch semantics or trace payload/order.
Those contracts are covered by tests/runtime/test_refactor_contracts.py and flow tests.
"""
from __future__ import annotations

import argparse
import ast
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Symbol:
    kind: str
    signature: str = ""
    target: tuple[str, str] | None = None
    methods: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = field(default_factory=dict)
    node: ast.FunctionDef | ast.AsyncFunctionDef | None = None


# This changes only the default work budget. Existing callers can still pass
# max_calls explicitly; record the exact baseline/current pair by export path.
COMPATIBLE_DEFAULT_CHANGES = {
    ("agent.maps.enrichment", "complete_map_evidence"): {"max_calls": ("24", "40")},
    ("agent.web.maps", "complete_map_evidence"): {"max_calls": ("24", "40")},
    ("agent.runtime.orchestrator", "complete_map_evidence"): {"max_calls": ("24", "40")},
}
COMPATIBLE_RETURN_CHANGES = {
    ("agent.llm.pricing", "estimate_usage_cost_cny"): ("float", "float | None"),
    ("agent.web.runs", "estimate_usage_cost_cny"): ("float", "float | None"),
}


def function_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    returns = ast.unparse(node.returns) if node.returns else ""
    return f"{type(node).__name__}({ast.unparse(node.args)})->{returns}"


def _argument_annotation(arg: ast.arg) -> str:
    return ast.unparse(arg.annotation) if arg.annotation else ""


def _defaults(args: ast.arguments) -> dict[str, str]:
    positional = [*args.posonlyargs, *args.args]
    positional_defaults = dict(zip(
        (arg.arg for arg in positional[len(positional) - len(args.defaults):]),
        (ast.unparse(value) for value in args.defaults),
    ))
    return {
        **positional_defaults,
        **{
            arg.arg: ast.unparse(value) if value is not None else "<required>"
            for arg, value in zip(args.kwonlyargs, args.kw_defaults)
        },
    }


def compatible_callable(
    before: ast.FunctionDef | ast.AsyncFunctionDef,
    after: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    default_changes: dict[str, tuple[str, str]] | None = None,
    return_changes: tuple[str, str] | None = None,
) -> bool:
    """Accept unchanged calls plus optional keyword-only parameters.

    Decorator metadata is intentionally outside Python call compatibility;
    tool schemas have separate runtime tests. Known default changes must be
    explicitly listed for the original export path.
    """
    if type(before) is not type(after):
        return False
    before_ret = ast.unparse(before.returns) if before.returns else ""
    after_ret = ast.unparse(after.returns) if after.returns else ""
    if before_ret != after_ret and return_changes != (before_ret, after_ret):
        return False

    old_args, new_args = before.args, after.args
    if len(old_args.posonlyargs) != len(new_args.posonlyargs):
        return False
    old_positional = [*old_args.posonlyargs, *old_args.args]
    new_positional = [*new_args.posonlyargs, *new_args.args]
    if len(old_positional) > len(new_positional):
        return False
    if any(
        old.arg != new.arg or _argument_annotation(old) != _argument_annotation(new)
        for old, new in zip(old_positional, new_positional[:len(old_positional)])
    ):
        return False
    if (old_args.vararg and (old_args.vararg.arg, _argument_annotation(old_args.vararg))) != (
        new_args.vararg and (new_args.vararg.arg, _argument_annotation(new_args.vararg))
    ):
        return False
    if (old_args.kwarg and (old_args.kwarg.arg, _argument_annotation(old_args.kwarg))) != (
        new_args.kwarg and (new_args.kwarg.arg, _argument_annotation(new_args.kwarg))
    ):
        return False

    old_kwonly = {arg.arg: arg for arg in old_args.kwonlyargs}
    new_kwonly = {arg.arg: arg for arg in new_args.kwonlyargs}
    if not old_kwonly.keys() <= new_kwonly.keys():
        return False
    if any(
        _argument_annotation(old_kwonly[name]) != _argument_annotation(new_kwonly[name])
        for name in old_kwonly
    ):
        return False
    if any(name not in old_kwonly and new_args.kw_defaults[index] is None
           for index, name in enumerate(arg.arg for arg in new_args.kwonlyargs)):
        return False

    old_defaults, new_defaults = _defaults(old_args), _defaults(new_args)
    if any(arg.arg not in new_defaults for arg in new_positional[len(old_positional):]):
        return False
    for name, old_default in old_defaults.items():
        new_default = new_defaults.get(name)
        if old_default == new_default:
            continue
        if (default_changes or {}).get(name) != (old_default, new_default):
            return False
    return True


def _extract_assigned_names(target: ast.expr) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        names: list[str] = []
        for item in target.elts:
            names.extend(_extract_assigned_names(item))
        return names
    if isinstance(target, ast.Starred):
        return _extract_assigned_names(target.value)
    return []


def module_symbols(source: str, module: str) -> dict[str, Symbol]:
    symbols: dict[str, Symbol] = {}
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            symbols[node.name] = Symbol("function", function_signature(node), node=node)
        elif isinstance(node, ast.ClassDef):
            bases = [ast.unparse(item) for item in node.bases]
            decorators = [ast.unparse(item) for item in node.decorator_list]
            keywords = [ast.unparse(item) for item in node.keywords]
            methods = {}
            for method in node.body:
                if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    # Keep getters and setters with the same name separately.
                    key = method.name + ":" + ",".join(ast.unparse(item) for item in method.decorator_list)
                    methods[key] = method
            symbols[node.name] = Symbol("class", repr((bases, decorators, keywords)), methods=methods)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                for name in _extract_assigned_names(target):
                    symbols[name] = Symbol("constant")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                symbols[bound] = Symbol("external", alias.name if alias.asname else bound)
        elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
            imported = node.module or ""
            if node.level:
                package = module.split(".")[:-node.level]
                imported = ".".join([*package, imported]).rstrip(".")
            for alias in node.names:
                if alias.name == "*":
                    raise ValueError(f"Wildcard export needs an explicit contract: {module}")
                bound = alias.asname or alias.name
                symbols[bound] = Symbol("alias", target=(imported, alias.name))
    return symbols


def resolve_symbol(tables: dict[str, dict[str, Symbol]], module: str, name: str,
                   seen: frozenset[tuple[str, str]] = frozenset()) -> Symbol | None:
    key = (module, name)
    if key in seen:
        return None
    symbol = tables.get(module, {}).get(name)
    if symbol is None or symbol.kind != "alias":
        return symbol
    assert symbol.target is not None
    target_module, target_name = symbol.target
    if target_module not in tables:
        return Symbol("external", f"{target_module}.{target_name}")
    child_module = f"{target_module}.{target_name}"
    if target_name not in tables[target_module] and child_module in tables:
        # Python also resolves `from package import child` as a submodule import.
        return Symbol("external", child_module)
    return resolve_symbol(tables, target_module, target_name, seen | {key})


def compare_exports(before: dict[str, str], after: dict[str, str]) -> tuple[list[str], int]:
    old = {module: module_symbols(source, module) for module, source in before.items()}
    new = {module: module_symbols(source, module) for module, source in after.items()}
    issues, checked = [], 0
    for module, bindings in old.items():
        for name in bindings:
            checked += 1
            expected = resolve_symbol(old, module, name)
            actual = resolve_symbol(new, module, name)
            path = f"{module}.{name}"
            if actual is None:
                issues.append(f"missing export: {path}")
            elif expected is None or expected.kind != actual.kind:
                issues.append(f"signature/kind drift: {path}")
            elif expected.kind == "function":
                if not expected.node or not actual.node or not compatible_callable(
                    expected.node,
                    actual.node,
                    default_changes=COMPATIBLE_DEFAULT_CHANGES.get((module, name)),
                    return_changes=COMPATIBLE_RETURN_CHANGES.get((module, name)),
                ):
                    issues.append(f"signature/kind drift: {path}")
            elif expected.signature != actual.signature:
                issues.append(f"signature/kind drift: {path}")
            elif expected.kind == "class":
                for method, old_node in expected.methods.items():
                    new_node = actual.methods.get(method)
                    if not new_node or not compatible_callable(old_node, new_node):
                        issues.append(f"method drift: {path}.{method}")
    return issues, checked


def trace_events(sources: dict[str, str]) -> set[str]:
    events = set()
    for source in sources.values():
        for node in ast.walk(ast.parse(source)):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "event" and node.args
                    and isinstance(node.args[0], ast.Constant)):
                events.add(str(node.args[0].value))
    return events


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT).decode("utf-8")


def load_sources(base: str) -> tuple[dict[str, str], dict[str, str]]:
    before = {}
    # Read the baseline tree, not the index: staged new modules have no old API.
    for name in git("ls-tree", "-r", "--name-only", base, "--", "agent").splitlines():
        if name.endswith(".py"):
            module = name.removesuffix(".py").replace("/", ".")
            if module.endswith(".__init__"):
                module = module.removesuffix(".__init__")
            before[module] = git("show", f"{base}:{name}")
    after = {}
    for path in sorted((ROOT / "agent").rglob("*.py")):
        module = path.relative_to(ROOT).with_suffix("").as_posix().replace("/", ".")
        if module.endswith(".__init__"):
            module = module.removesuffix(".__init__")
        after[module] = path.read_text(encoding="utf-8")
    return before, after


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="HEAD", help="Git revision to compare; pin the pre-refactor commit after committing")
    args = parser.parse_args()
    before, after = load_sources(args.base)
    issues, checked = compare_exports(before, after)
    old_events, new_events = trace_events(before), trace_events(after)
    added, removed = sorted(new_events - old_events), sorted(old_events - new_events)
    issues += [f"trace event added: {name}" for name in added]
    issues += [f"trace event removed: {name}" for name in removed]
    print(f"baseline: {args.base}; modules: {len(before)}; module-qualified exports checked: {checked}")
    print(f"trace event names: added={added} removed={removed}")
    print("Scope: exports, function/method signatures and event names; not runtime behavior or payload/order.")
    for issue in issues:
        print(issue)
    print("OK" if not issues else f"{len(issues)} problem(s)")
    return int(bool(issues))


if __name__ == "__main__":
    sys.exit(main())

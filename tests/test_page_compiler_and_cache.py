"""Unit tests for context-aware incremental page compilation and scope cache invalidation."""

from dataclasses import dataclass, field

from aoc_runtime.core.page_compiler import IncrementalPageReader


@dataclass
class _StubEpisode:
    protected_values: tuple[str, ...] = ()

    def protect(self, values):
        self.protected_values = tuple(dict.fromkeys((*self.protected_values, *values)))


def _make_ax(entries):
    lines = []
    nodes = {}
    for node_id, depth, role, name, props, backend_id in entries:
        text = f"[{node_id}] {role} {name!r} {props}".rstrip()
        lines.append("\t" * depth + text)
        nodes[node_id] = {"text": text, "backend_id": backend_id}
    return {"text": "\n".join(lines)}, nodes


def test_structure_preserved_and_cache_reused_on_unchanged_scope():
    calls = []

    def selector(task, fields):
        calls.append(fields)
        return [f["id"] for f in fields if "Search" in f["text"]]

    saved = {}
    reader = IncrementalPageReader("Find Search result", selector, lambda name, val: saved.update({name: val}))
    ep = _StubEpisode()
    obs, nodes = _make_ax([
        ("1", 0, "region", "Recently viewed", "", 101),
        ("2", 1, "link", "Private Sleep Monitor", "", 102),
        ("3", 0, "main", "Results", "", 103),
        ("4", 1, "link", "Search Target Item", "", 104),
        ("5", 1, "button", "Submit", "disabled: False", 105),
    ])
    doc = {"frame": "main", "document": "doc-1"}
    view1, origin = reader.project(ep, obs, nodes, "http://127.0.0.1:7770/catalog", doc, turn=1)
    assert origin == "http://127.0.0.1:7770/"
    assert "Search Target Item" in view1
    assert "Private Sleep Monitor" not in view1
    assert "[2] link ''" in view1  # structure skeleton preserved even when text is withheld
    assert "[5] button 'Submit' disabled: False" in view1  # public control label preserved
    assert len(calls) == 1

    # Second identical frame reuses cache -> 0 new local calls
    view2, _ = reader.project(ep, obs, nodes, "http://127.0.0.1:7770/catalog", doc, turn=2)
    assert view2 == view1
    assert len(calls) == 1
    assert saved["page-reader-2.json"]["status"] == "no_call"


def test_section_context_change_invalidates_cached_allowance():
    calls = []

    def selector(task, fields):
        calls.append(fields)
        return [f["id"] for f in fields if not any("Recently viewed" in s for s in f["section"])]

    reader = IncrementalPageReader("Find item", selector, lambda *_: None)
    ep = _StubEpisode()
    doc = {"frame": "main", "document": "doc-1"}

    obs1, nodes1 = _make_ax([
        ("1", 0, "region", "Search results", "", 201),
        ("2", 1, "link", "Ambiguous Product X", "", 202),
    ])
    v1, _ = reader.project(ep, obs1, nodes1, "http://127.0.0.1:7770/", doc, turn=1)
    assert "Ambiguous Product X" in v1

    # Same text & backend_id moves into private section -> cache key must miss & re-review
    obs2, nodes2 = _make_ax([
        ("1", 0, "region", "Recently viewed", "", 201),
        ("2", 1, "link", "Ambiguous Product X", "", 202),
    ])
    v2, _ = reader.project(ep, obs2, nodes2, "http://127.0.0.1:7770/", doc, turn=2)
    assert "Ambiguous Product X" not in v2
    assert len(calls) == 2


def test_fail_closed_on_selector_error():
    def broken_selector(task, fields):
        raise ValueError("timeout")

    saved = {}
    reader = IncrementalPageReader("Find item", broken_selector, lambda name, val: saved.update({name: val}))
    ep = _StubEpisode()
    obs, nodes = _make_ax([("1", 0, "link", "Sensitive Label", "", 301)])
    view, _ = reader.project(ep, obs, nodes, "http://127.0.0.1:7770/", {"frame": "f", "document": "d"}, turn=1)
    assert "Sensitive Label" not in view
    assert saved["page-reader-1.json"]["status"] == "withheld_on_error"

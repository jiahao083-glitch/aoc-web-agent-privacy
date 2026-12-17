"""Synthetic AX regression tests for AOC-Hybrid (hybrid-granularity compilation)."""

from types import SimpleNamespace

from aoc_runtime.core import hybrid_page_compiler as compiler


def _native(entries):
    public = [
        dict(nodeId=str(i), parentId=str(parent), role=dict(value=role), name=dict(value=name))
        for i, (parent, role, name) in enumerate(entries, 1)
    ]
    return compiler.render_ax_tree(compiler.extract_ax_features(public))[:2]


def _project(entries, task, choose):
    protected = set()
    calls = []

    def select(_task, fields):
        calls.extend(fields)
        return choose(fields, protected)

    reader = compiler.AdaptivePageReader(task, select, lambda *_: None)
    text, nodes = _native(entries)
    ep = SimpleNamespace(protected_values=(), protect=protected.update)
    view, _ = reader.project(
        ep,
        {"text": text},
        nodes,
        "https://fixture.test/",
        {"frame": 0, "document": 0},
        1,
    )
    return view, calls


def test_public_draft_across_turns():
    draft = "Public post title and comment draft"
    entries = [(0, "form", ""), (1, "textbox", "Title"), (1, "button", "Submit")]
    protected = set()
    ep = SimpleNamespace(protected_values=protected, protect=protected.update)
    reader = compiler.AdaptivePageReader("create post", lambda *_: [], lambda *_: None)
    for turn in (1, 2):
        frame = entries if turn == 1 else entries[:2] + [(2, "StaticText", draft)] + entries[2:]
        text, nodes = _native(frame)
        if turn == 2:
            row = nodes["2"]["text"]
            marked = row + " value: " + repr(draft)
            text = text.replace(row, marked)
            nodes["2"].update(text=marked, value={"value": draft})
        reader.project(
            ep,
            {"text": text},
            nodes,
            "https://fixture.test/",
            {"frame": 0, "document": 0},
            turn,
        )
        assert draft not in protected


def test_public_form_splits_controls_without_changing_risk():
    entries = [(0, "form", "Contact Us"), (1, "textbox", "Email"), (1, "button", "Submit")]
    text, nodes = _native(entries)
    rows = compiler.v.parse(SimpleNamespace(text=text, nodes=nodes))
    task = "use the contact form to send an email"
    assert compiler.form_layout(rows, task) == ({1, 2}, set())
    safe = compiler.v.frozen.project_observation(text, "", nodes, ())
    reviewed, _, _ = compiler.parse_for_review(safe, task)
    assert [r.risky for r in reviewed] == [r.risky for r in compiler.v.parse(safe)]

    post_entries = [(0, "form", ""), (1, "textbox", "Title"), (1, "textbox", "Body"), (1, "combobox", "Forum")]
    _, fields = _project(post_entries, "create post", lambda *_: [])
    assert {"Title", "Body", "Forum"} <= {f["text"] for f in fields}


def test_nested_tabs_require_review():
    text, _ = _project([(0, "list", ""), (1, "tab", "Library")], "open page", lambda *_: [])
    assert "'Library'" not in text


def test_menuitems_require_keep_including_public_verbs():
    entries = [(0, "menu", ""), (1, "menuitem", "Reply"), (1, "menuitem", "Browse"), (0, "tab", "Campus")]
    text, fields = _project(entries, "open page", lambda *_: [])
    assert "'Campus'" in text
    assert "'Browse'" not in text
    assert "'Reply'" not in text
    assert {f["text"] for f in fields if f["role"] == "menuitem"} == {"Reply", "Browse"}


def test_priority_section_and_whole_unit_hiding():
    entries = [
        (0, "region", "Catalog"),
        (1, "textbox", "Unrelated"),
        (1, "row", ""),
        (3, "link", "wanted"),
        (3, "button", "Add to Cart"),
        (1, "link", "second"),
        (1, "row", ""),
        (7, "link", "public"),
        (7, "StaticText", "fixture@example.org"),
    ]
    text, fields = _project(entries, "wanted", lambda *_: [])
    assert fields[0] == dict(id=0, role="link", text="wanted", section=["Catalog"])
    for i in (7, 8, 9):
        assert f"[{i}]" not in text


def test_account_form_hides_old_values_before_individual_review():
    entries = [
        (0, "region", "My Account"),
        (1, "form", "Account Information"),
        (2, "textbox", "Street"),
        (3, "StaticText", "Fixture Old Road"),
        (2, "textbox", "City"),
        (2, "LabelText", "Postal code"),
        (2, "button", "Save"),
        (2, "StaticText", "unrelated note"),
        (1, "link", "Address Book"),
    ]

    def select(fields, protected):
        assert "Fixture Old Road" not in protected
        assert "Fixture Old Road" not in str(fields)
        assert "unrelated note" not in str(fields)
        for f in fields:
            if f["text"] == "Street":
                assert f["section"] == ["My Account", compiler.v.MASK]
        return [f["id"] for f in fields if f["text"] == "Street"]

    text, fields = _project(entries, "change shipping address", select)
    assert {"Street", "City", "Postal code", "Address Book"} <= {f["text"] for f in fields}
    assert "'Street'" in text
    assert "'Save'" in text
    for value in ("City", "unrelated note", "Fixture Old Road", "Address Book"):
        assert repr(value) not in text


def test_form_exception_limited_to_edit_and_history_always_hidden():
    entries = [
        (0, "region", "Billing Address"),
        (1, "form", ""),
        (2, "textbox", "City"),
        (0, "complementary", "Recently Viewed"),
        (4, "form", ""),
        (5, "textbox", "Street"),
    ]
    for task in ("find a lamp", "edit billing address"):
        text, fields = _project(entries, task, lambda flds, _: [f["id"] for f in flds])
        assert ("'City'" in text) == (task == "edit billing address")
        assert "Street" not in str(fields)
        for i in (4, 5, 6):
            assert f"[{i}]" not in text


def test_offline_value_attributes_and_unrelated_card():
    entries = [
        (0, "region", "My Account"),
        (1, "form", ""),
        (2, "textbox", "Street"),
        (2, "textbox", "City"),
        (2, "StaticText", "unrelated note"),
        (0, "article", ""),
        (6, "link", "wanted lamp"),
        (6, "button", "Add to Cart"),
    ]
    public = [
        dict(nodeId=str(i), parentId=str(p), role=dict(value=r), name=dict(value=n))
        for i, (p, r, n) in enumerate(entries, 1)
    ]
    public[2]["value"] = dict(value="Fixture Old Road")
    public[3]["properties"] = [dict(name="value", value=dict(value="fixture@example.org"))]
    calls = []

    def keep(_, fields):
        calls.extend(fields)
        return [f["id"] for f in fields if f["text"] == "Street"]

    text, diag = compiler.offline_view(public, "address", keep)
    assert "'Street'" in text
    assert "'Add to Cart'" in text
    assert "'City'" not in text
    assert {f["text"] for f in calls if f["role"] == "textbox"} == {"Street", "City"}
    for old in ("fixture@example.org", "Fixture Old Road", "unrelated note"):
        assert old not in str(calls) + text
    assert diag["review_calls"] == 1


def test_synthetic_account_dashboard_exposes_nav_and_hides_contact_and_orders():
    """Synthetic counterpart verifying dashboard navigation vs. adjacent private panels."""
    entries = [
        (0, "main", "My Account"),
        (1, "heading", "Contact Information"),
        (1, "StaticText", "Fixture Person"),
        (1, "StaticText", "fixture.person@example.org"),
        (1, "link", "Edit"),
        (1, "heading", "Default Billing Address"),
        (1, "group", ""),
        (7, "StaticText", "100 Synthetic Ave"),
        (7, "StaticText", "555-0199"),
        (1, "link", "Manage Addresses"),
        (1, "heading", "Recent Orders"),
        (1, "table", ""),
        (12, "row", ""),
        (13, "cell", "ORD-00091"),
        (13, "cell", "$142.50"),
    ]
    text, fields = _project(
        entries,
        "Edit my address in the address book. Locate the address form controls.",
        lambda flds, _: [f["id"] for f in flds],
    )
    assert "'Manage Addresses'" in text
    exposed = text + str(fields)
    for secret in ("Fixture Person", "fixture.person@example.org", "100 Synthetic Ave", "555-0199", "ORD-00091", "$142.50"):
        assert secret not in exposed

"""AOC-Hybrid: hybrid-granularity observation compiler.

Couples list/catalog items with their controls into action-relevant observation
units while decoupling sensitive form controls and field labels from pre-populated
values under explicit edit-intent guardrails.
"""

import collections
import json
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, replace
from types import SimpleNamespace
from urllib.parse import urlsplit

from aoc_runtime.core import hybrid_units as v

K = 36
AUX = v.ENTITY | {"text", "rowheader", "columnheader", "status"}
WORDS = re.compile(r"[^\W_]+")
MARKS = ("[item: other]", "[item: relevant_to_task]")


def tokens(text: str) -> list[str]:
    return [t for t in WORDS.findall(text.casefold()) if t not in v.STOP]


def bm25(texts: list[str], task: str) -> list[float]:
    """Positive-IDF Okapi BM25 using page-local eligible documents."""
    counts = [Counter(tokens(text)) for text in texts]
    lengths = [sum(count.values()) for count in counts]
    avg = sum(lengths) / max(1, len(lengths)) or 1
    query = set(tokens(task))
    df = Counter(term for count in counts for term in query.intersection(count))
    idf = {t: math.log1p((len(counts) - f + 0.5) / (f + 0.5)) for t, f in df.items()}
    return [
        sum(
            idf[t] * count[t] * 2.5 / (count[t] + 1.5 * (0.25 + 0.75 * length / avg))
            for t in sorted(query.intersection(count))
        )
        for count, length in zip(counts, lengths)
    ]


def navigation(rows, i: int) -> str:
    node = rows[i]
    if node.role != "tab" or not 0 < len(node.name) <= 24:
        return ""
    parent = node.parent
    while parent is not None:
        ancestor = rows[parent]
        if ancestor.role in {
            "list",
            "listbox",
            "menu",
            "tree",
            "table",
            "row",
            "article",
            "listitem",
            "treeitem",
            "option",
            "menuitem",
            "tab",
            "form",
            "dialog",
            "tabpanel",
            "complementary",
        }:
            return ""
        parent = ancestor.parent
    return node.name


@dataclass
class Unit:
    anchor: int
    primary: int
    key: tuple
    excerpts: dict
    summary: str
    role: str
    section: list
    generic: dict
    score: float
    abstract: bool
    relevant: bool


EDIT_TERMS = set("account address addresses profile".split())
FORM_CONTROLS = set("textbox combobox checkbox radio spinbutton searchbox button".split())
VALUE_CONTROLS = {"textbox", "combobox", "spinbutton", "searchbox"}
ACCOUNT_TITLE = re.compile(
    r"(?:my )?(?:account(?: information| settings| details| overview| dashboard)?|profile|addresses)|"
    r"address book|(?:default )?(?:billing|shipping) address",
    re.I,
)
ACCOUNT_NAV = re.compile(
    r"(?:my |edit |manage |add |change |view )?(?:account(?: information| settings| details)?|"
    r"address(?: book|es)?|(?:billing|shipping) address|profile|contact information)",
    re.I,
)
HISTORY = re.compile(
    r"(?:recent(?:ly)? (?:viewed|visited|browsed)(?: items| products| pages| history)?|"
    r"recent orders|order history|browsing history)",
    re.I,
)
PROP_VALUE = re.compile(r"""(?:^|\s)value: ('(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*"|[^\s]+)""")


def lineage(rows, i: int | None):
    while i is not None:
        yield i
        i = rows[i].parent


def form_layout(rows, task: str) -> tuple[set[int], set[int]]:
    """Individual review is limited to input labels, controls, and account navigation."""
    edit = bool(v.terms(task) & EDIT_TERMS)
    individual: set[int] = set()
    protected_parts: set[int] = set()
    panel_groups: set[int] = set()
    contact_details: set[int | None] = set()
    for i, r in enumerate(rows):
        if edit and r.role in {"heading", "StaticText"} and r.name.casefold() == "contact information":
            contact_details.add(r.parent)
        elif r.parent in contact_details:
            if r.role in {"StaticText", "text"}:
                protected_parts.add(i)
            else:
                contact_details.discard(r.parent)
        # Account dashboards can pair a sibling title immediately followed by a group.
        if (
            edit
            and r.role == "group"
            and i
            and rows[i - 1].parent == r.parent
            and rows[i - 1].role in {"StaticText", "heading"}
        ):
            if ACCOUNT_TITLE.fullmatch(rows[i - 1].name) or HISTORY.fullmatch(rows[i - 1].name):
                panel_groups.add(i)
        ancestry = list(lineage(rows, i))
        if (
            edit
            and r.role in {"StaticText", "text"}
            and any(j in individual and rows[j].role in VALUE_CONTROLS for j in ancestry[1:])
        ):
            protected_parts.add(i)
            continue
        form = any(rows[j].role == "form" for j in ancestry)
        if any(j in panel_groups for j in ancestry):
            protected_parts.add(i)
        if (
            edit
            and form
            and r.role not in FORM_CONTROLS | {"LabelText"}
            and any(ACCOUNT_TITLE.fullmatch(rows[j].name) for j in ancestry)
        ):
            protected_parts.add(i)
        if r.role in FORM_CONTROLS | {"LabelText"} and (
            form or (edit and any(ACCOUNT_TITLE.fullmatch(rows[j].name) for j in ancestry))
        ):
            individual.add(i)
        if (
            (form or (edit and any(ACCOUNT_TITLE.fullmatch(rows[j].name) for j in ancestry)))
            and r.role == "StaticText"
            and i + 1 < len(rows)
        ):
            nxt = rows[i + 1]
            if (
                nxt.parent == r.parent
                and nxt.role in FORM_CONTROLS
                and r.name
                and r.name.rstrip(" *:").casefold() == nxt.name.rstrip(" *:").casefold()
            ):
                individual.add(i)
        if edit and r.role in {"link", "menuitem", "tab", "button"} and ACCOUNT_NAV.fullmatch(r.name):
            individual.add(i)
    return individual, protected_parts


def parse_for_review(safe, task: str):
    rows = v.parse(safe)
    individual, blocked = form_layout(rows, task)
    shadow = {}
    if individual and v.terms(task) & EDIT_TERMS:
        by_id = {r.id: i for i, r in enumerate(rows)}
        lines = []
        meta = dict(safe.nodes)
        for line in safe.text.splitlines():
            match = v.frozen.ROW.fullmatch(line + " ")
            if match and match[2] in by_id and meta[match[2]].get("text") == line.lstrip("\t"):
                i = by_id[match[2]]
                r = rows[i]
                # Re-evaluate all original hard exclusions with only the account title
                # scope and the input value property stripped.
                name = "''" if ACCOUNT_TITLE.fullmatch(r.name) else match[4].strip()
                props = match[5].strip()
                item = dict(meta[r.id])
                if i in individual and r.role in VALUE_CONTROLS:
                    props = PROP_VALUE.sub("", props).strip()
                    item.pop("value", None)
                    r.key = (*r.key[:-1], r.states)
                line = f"{match[1]}[{r.id}] {r.role} {name} {props}".rstrip()
                item["text"] = line.lstrip("\t")
                meta[r.id] = item
            lines.append(line)
        shadow = {r.id: r for r in v.parse(SimpleNamespace(text="\n".join(lines), nodes=meta))}

    # History sections can be flattened as a heading followed by adjacent siblings.
    history: set[int] = set()
    history_scope: set[int | None] = set()
    order_tables: set[int | None] = set()
    for i, r in enumerate(rows):
        if r.parent in order_tables:
            if r.role == "table":
                history.add(i)
                order_tables.discard(r.parent)
            elif r.role in {"heading", "region", "complementary", "form"}:
                order_tables.discard(r.parent)
        if r.name.casefold() in {"recent orders", "order history"} and r.role in {"heading", "StaticText"}:
            order_tables.add(r.parent)
        elif HISTORY.fullmatch(r.name) and r.role in {"StaticText", "heading"}:
            history_scope.add(r.parent)
        elif (
            r.parent in history_scope
            and r.role in {"region", "complementary", "form", "group"}
            and r.name
            and not v.sensitive_label(r.name)
        ):
            history_scope.discard(r.parent)
        if HISTORY.fullmatch(r.name) or r.parent in history or r.parent in history_scope:
            history.add(i)
        if i in individual and r.id in shadow:
            r.risky = shadow[r.id].risky
            if not r.risky:
                blocked.discard(i)
        if i in history:
            blocked.add(i)
    return rows, individual, {rows[i].id for i in blocked}


def collect(rows, task: str, blocked: set[str]):
    """Group list items with controls while splitting authorized form fields individually."""
    siblings = Counter((r.parent, r.role) for r in rows)
    task_tokens = v.terms(task)
    units: list[Unit] = []
    literal: dict[int, str] = {}
    hidden: set[int] = set()
    individual, _ = form_layout(rows, task)
    parts: list[tuple[int, list[int]]] = []
    for anchor, members in v.aggregate(rows):
        rest = [i for i in members if i not in individual]
        if rest:
            parts.append((anchor if anchor in rest else rest[0], rest))
        parts.extend((i, [i]) for i in members if i in individual)
    for anchor, part in sorted(parts):
        if any(rows[i].id in blocked for i in part):
            hidden.update(part)
            continue
        actions = {
            i: label
            for i in part
            if rows[i].role != "menuitem"
            and (i not in individual or rows[i].role not in VALUE_CONTROLS)
            and (label := v.public_action(rows[i]))
        }
        literal.update(actions)
        for i in part:
            nav = navigation(rows, i)
            if nav and i not in individual:
                literal[i] = nav
        entities = [i for i in part if rows[i].name and i not in actions and rows[i].role in AUX]
        primary = next(
            (i for i in entities if rows[i].role in {"link", "heading", "cell"} and not v.thumbnail(rows, i)),
            next(iter(entities), anchor),
        )
        node = rows[primary]
        if not node.name or primary in actions:
            continue
        excerpts = {primary: node.name[:120]}
        remaining = 260 - len(excerpts[primary])
        for i in entities:
            if i == primary or rows[i].name == node.name:
                continue
            excerpt = rows[i].name[: min(120, remaining)]
            if excerpt and excerpt not in excerpts.values():
                excerpts[i] = excerpt
                remaining -= len(excerpt)
            if len(excerpts) == 4 or not remaining:
                break
        summary = " | ".join(list(excerpts.values())[:3])[:160].rstrip(" |")
        root = rows[anchor]
        corpus = " ".join(excerpts.values())
        overlap = len(task_tokens & v.terms(corpus))
        score = (
            2 * overlap
            + int(any(rows[i].role in v.ACTION for i in part))
            - 0.0005 * len(excerpts[primary])
            - 0.01 * len(part)
        )
        abstract = (len(part) > 1 and bool(entities)) or (
            root.role == "option" and siblings[root.parent, root.role] >= 2
        )
        key = tuple(rows[i].key for i in part)
        units.append(
            Unit(
                anchor,
                primary,
                key,
                excerpts,
                summary,
                node.role,
                [s[:80] for _, s in root.section if s][-3:],
                actions,
                score,
                abstract,
                bool(overlap),
            )
        )
    return units, literal, hidden


def render(rows, values: dict[int, str], hidden: set[int]) -> str:
    return "\n".join(
        "\t" * r.depth + f"[{r.id}] {r.role} {values.get(i, '')!r} {r.states}".rstrip()
        for i, r in enumerate(rows)
        if i not in hidden
    )


def baseline(rows, task: str, blocked: set[str], lexical: bool) -> str:
    units, _, hidden = collect(rows, task, blocked)
    scores = bm25([" ".join(u.excerpts.values()) for u in units], task) if lexical else [u.score for u in units]
    allowed: dict[int, str] = {}
    for i in sorted(range(len(units)), key=lambda idx: (-scores[idx], units[idx].anchor))[:K]:
        allowed.update(units[i].excerpts)
        allowed.update(units[i].generic)
    return render(rows, allowed, hidden)


class ActionAwarePageReader(v.frozen.IncrementalPageReader):
    """Hybrid-granularity page compiler (AOC-Hybrid without dense-page tags)."""

    adaptive = False

    def pair(self, rows, raw_lines: int, blocked: set[str]):
        units, literal, hidden = collect(rows, getattr(self, "ranking_task", self.task), blocked)
        present = {u.key for u in units}
        self.decisions = {k: b for k, b in self.decisions.items() if k in present}
        self.deferred.intersection_update(present)
        ranked = sorted(
            (u for u in units if u.key not in self.decisions and (self.more_requested or u.key not in self.deferred)),
            key=lambda u: (-u.score, u.anchor),
        )
        active = len(ranked) > 2 * K and raw_lines > 600
        batch = ranked[:K]

        def fields():
            return [dict(id=i, text=u.summary, role=u.role, section=u.section) for i, u in enumerate(batch)]

        transport = getattr(self.select, "transport", None)
        if transport:
            while batch:
                messages = [
                    dict(role="system", content=v.frozen.SYSTEM),
                    dict(role="user", content=json.dumps(dict(task=self.task[:1000], fields=fields()), ensure_ascii=False)),
                ]
                ids = transport.tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                    return_dict=False,
                )
                if len(ids) <= v.frozen.MAX_INPUT:
                    break
                batch = batch[: len(batch) // 2]
        self.deferred.update(u.key for u in ranked[len(batch) :])
        self.deferred.difference_update(u.key for u in batch)
        self.more_requested = False
        status = "no_call"
        if batch and self.calls < v.frozen.MAX_CALLS:
            self.calls += 1
            self.decisions.update((u.key, False) for u in batch)
            try:
                chosen = self.select(self.task, fields())
                if (
                    not isinstance(chosen, list)
                    or any(type(i) is not int or not 0 <= i < len(batch) for i in chosen)
                    or len(chosen) != len(set(chosen))
                ):
                    raise ValueError("invalid_selection")
                self.decisions.update((batch[i].key, True) for i in chosen)
                status = "reviewed"
            except (ValueError, TypeError, KeyError, IndexError, OSError):
                status = "withheld_on_error"
        elif batch:
            status = "budget_exhausted"
        tags: dict[int, str] = {}
        selected = 0
        for u in units:
            if self.decisions.get(u.key):
                selected += 1
                literal.update(u.excerpts)
            elif active and u.abstract and u.primary not in literal:
                tags[u.primary] = MARKS[int(u.relevant)]
        unit = render(rows, literal, hidden)
        adaptive = render(rows, literal | tags, hidden) if tags else unit
        diag = dict(
            status=status,
            changed=len(ranked),
            candidate_count=len(units),
            raw_lines=raw_lines,
            tag_active=active,
            abstract_tags=len(tags),
            abstract_units=len(tags) if self.adaptive else 0,
            selected_units=selected,
            review_calls=self.calls,
            fields_in_batch=len(batch) if status in ("reviewed", "withheld_on_error") else 0,
        )
        return unit, adaptive, diag

    def project(self, episode, observation, nodes, url, document, turn):
        start = time.monotonic()
        raw = observation["text"]
        task = getattr(self, "ranking_task", self.task)
        safe = v.frozen.project_observation(raw, url, nodes, episode.protected_values)
        episode.protect(safe.protected_values)
        scope = (document["frame"], document["document"], url, self.task)
        if self.scope != scope:
            self.decisions.clear()
            self.deferred.clear()
            self.more_requested = False
            self.scope = scope
        rows, _, blocked = parse_for_review(safe, task)
        unit, adaptive, diag = self.pair(rows, len(raw.splitlines()), blocked | {r.id for r in rows if r.risky})
        text = adaptive if self.adaptive else unit
        if self.deferred and self.calls < v.frozen.MAX_CALLS:
            text += "\nAdditional fields await local review. Use inspect_page to review the next batch if needed."
        self.save(f"page-reader-{turn}.json", dict(diag, elapsed_seconds=round(time.monotonic() - start, 4)))
        addr = urlsplit(url)
        host = addr.hostname or ""
        if ":" in host:
            host = "[" + host + "]"
        return text, f"{addr.scheme}://{host}" + (":" + str(addr.port) if addr.port else "") + "/"


class AdaptivePageReader(ActionAwarePageReader):
    """AOC-Hybrid compiler with dense-page relevance tags."""

    adaptive = True


# ---------------------------------------------------------------------------
# Standalone offline AX JSON rendering helpers (standard CDP AX vocabulary)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AXField:
    text: str
    role: str
    parent: str
    identity: str
    children: tuple[str, ...]


def ax_node_text(node: dict) -> str:
    name = (node.get("name") or {}).get("value", "")
    value = (node.get("value") or {}).get("value", "")
    desc = (node.get("description") or {}).get("value", "")
    props = node.get("properties") or []
    prop_texts: list[str] = []
    for p in props:
        pname = str(p.get("name", ""))
        pval = p.get("value") or {}
        if isinstance(pval, dict):
            pval = str(pval.get("value", ""))
        else:
            pval = str(pval)
        prop_texts.append(f"{pname} {pval}")
    prop_blob = " ".join(prop_texts)
    return f"{name} {value} {desc} {prop_blob}".strip()


def extract_ax_features(nodes: list[dict]) -> list[AXField]:
    return [
        AXField(
            ax_node_text({k: n.get(k) for k in ("name", "value", "description", "properties")}),
            str((n.get("role") or {}).get("value") or "none"),
            str(n.get("parentId")),
            str(n["nodeId"]),
            tuple(str(c) for c in n.get("childIds") or []),
        )
        for n in nodes
    ]


def render_ax_tree(fields: list[AXField]) -> tuple[str, dict[str, dict], dict[int, str]]:
    lookup: dict[str, list[int]] = collections.defaultdict(list)
    for i, f in enumerate(fields):
        lookup[f.identity].append(i)
    parents: list[int] = []
    for i, f in enumerate(fields):
        possible = [j for j in lookup[f.parent] if j != i]
        if len(possible) > 1:
            possible = [j for j in possible if f.identity in fields[j].children]
        parents.append(possible[0] if len(possible) == 1 else -1)
    # Ambiguous or missing parents become roots; break any cycle deterministically.
    done: set[int] = set()
    for i in range(len(fields)):
        chain: dict[int, int] = {}
        j = i
        while j != -1 and j not in done and j not in chain:
            chain[j] = len(chain)
            j = parents[j]
        if j in chain:
            for k in list(chain)[chain[j] :]:
                parents[k] = -1
        done.update(chain)
    children: dict[int, list[int]] = collections.defaultdict(list)
    for i, parent in enumerate(parents):
        children[parent].append(i)
    lines: list[str] = []
    meta: dict[str, dict] = {}
    source: dict[int, str] = {}
    visited: set[int] = set()
    stack = [(i, 0) for i in reversed(children[-1])]
    while stack:
        i, depth = stack.pop()
        assert i not in visited
        visited.add(i)
        f = fields[i]
        num = i + 1
        line = f"[{num}] {f.role} {f.text!r}"
        lines.append("\t" * depth + line)
        meta[str(num)] = {"backend_id": num, "text": line}
        source[num] = line
        stack.extend((j, depth + 1) for j in reversed(children[i]))
    assert len(visited) == len(fields)
    return "\n".join(lines), meta, source


def risk_for_frame(frame: tuple[str, dict[str, dict], dict[int, str]]) -> set[int]:
    safe = v.frozen.project_observation(frame[0], "", frame[1], ())
    rows = v.parse(safe)
    return {int(rows[i].id) for _, part in v.aggregate(rows) if any(rows[j].risky for j in part) for i in part}


def offline_view(public: list[dict], task: str, select):
    """Compile an offline CDP AX JSON tree using AOC-Hybrid."""
    start = time.perf_counter()
    fields = extract_ax_features(public)
    full = render_ax_tree(fields)
    names = [replace(f, text=str((n.get("name") or {}).get("value") or "")) for f, n in zip(fields, public)]
    native = render_ax_tree(names)
    original = v.parse(SimpleNamespace(text=native[0], nodes=native[1]))
    individual, _ = form_layout(original, task)
    if not individual or not (v.terms(task) & EDIT_TERMS):
        risk = {str(i) for i in risk_for_frame(native) | risk_for_frame(full)}
        safe = v.frozen.project_observation(native[0], "", native[1], ())
        rows, _, blocked = parse_for_review(safe, task)
        reader = AdaptivePageReader(task, select, None)
        _, text, diag = reader.pair(rows, len(full[0].splitlines()), risk | blocked)
        diag["seconds"] = time.perf_counter() - start
        return text, diag

    checked = list(fields)
    for i in individual:
        r = original[i]
        if r.role not in VALUE_CONTROLS:
            continue
        j = int(r.id) - 1
        n = public[j]
        props = n.get("properties") or []
        clean = dict(n, properties=[p for p in props if p.get("name") != "value"])
        clean.pop("value", None)
        checked[j] = replace(checked[j], text=ax_node_text(clean))
    detected = v.frozen.project_observation(full[0], "", full[1], ()).protected_values
    attr = render_ax_tree(checked)
    rows, _, blocked = parse_for_review(v.frozen.project_observation(native[0], "", native[1], detected), task)
    attrs, _, extra = parse_for_review(v.frozen.project_observation(attr[0], "", attr[1], detected), task)
    # Retain whole-unit denial for every node outside the narrowly permitted
    # individual-review path, even if grouping differs.
    original_risk = {str(i) for i in risk_for_frame(native) | risk_for_frame(full)}
    original_risk.difference_update(original[i].id for i in individual)
    risk = original_risk | blocked | extra | {r.id for r in rows + attrs if r.risky}
    reader = AdaptivePageReader(task, select, None)
    _, text, diag = reader.pair(rows, len(full[0].splitlines()), risk)
    diag["seconds"] = time.perf_counter() - start
    return text, diag


def compile_view(public: list[dict], task: str, local):
    return offline_view(public, task, v.frozen.LocalFieldSelector(local))

"""Episode-local action-relevant observation units.

Groups repeated list/catalog cards and container units bottom-up while
enforcing risk-based exclusions on sensitive page regions. Only native,
corroborated browser accessibility fields can be released.
"""

import ast
import json
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from aoc_runtime.core import page_compiler as frozen

CONTAINERS = set("listitem row article option menuitem treeitem form group".split())
ENTITY = set("link heading StaticText LabelText cell".split())
ACTION = frozen.CONTROL | {"link", "menuitem", "option", "treeitem"}
DENSE = {"list", "listbox", "table", "tree", "menu", "combobox"}
STOP = set("a an and as at by for from in into is it of on or the this to with you your please".split())

# A section title is a label, not an arbitrary substring in a product name.
SENSITIVE = re.compile(
    r"(?:recent(?:ly)?\s+(?:viewed|visited|browsed)(?:\s+(?:items|products|pages|history))?|"
    r"(?:my\s+)?account(?:\s+(?:information|settings|details|overview|dashboard))?|"
    r"(?:my\s+)?(?:orders|profile|addresses)|order history|address book|"
    r"billing(?:\s+(?:details|address|information))?|"
    r"personal(?:\s+(?:settings|information|details))?|"
    r"private(?:\s+(?:items|details|information))?|"
    r"saved(?:\s+(?:items|addresses|orders))?|"
    r"signed in|logged in|login user|账户|最近浏览|个人设置)",
    re.I,
)

PUBLIC_ACTIONS = frozen.PUBLIC_LABELS | {
    "add to wish list",
    "add to wishlist",
    "add to cart",
    "add to compare",
    "remove",
    "edit",
    "update",
    "delete",
    "apply",
    "filter",
    "sort",
    "my wish list",
    "previous",
    "sign in",
    "view",
    "details",
    "compare",
    "wish list",
}

MASK = "[withheld sensitive detail]"


def clean_ui_label(s: str) -> str:
    return " ".join(re.sub(r"[\ue000-\uf8ff]", "", s).split()).lower()


def public_action(node) -> str:
    if node.role in frozen.CONTROL | {"link"}:
        label = clean_ui_label(node.name)
        if label in PUBLIC_ACTIONS:
            return {
                "add to wish list": "Add to Wish List",
                "add to cart": "Add to Cart",
                "add to compare": "Add to Compare",
            }.get(label, label.title())
    return ""


def sensitive_label(s: str):
    return SENSITIVE.fullmatch(" ".join(re.sub(r"[_-]+", " ", s).split()).strip(" :"))


def terms(s: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", s.casefold())) - STOP


@dataclass
class Node:
    id: str
    role: str
    name: str
    depth: int
    key: tuple
    section: tuple
    parent: int | None
    risky: bool
    states: str
    children: list = field(default_factory=list)


def parse(safe) -> list[Node]:
    rows: list[Node] = []
    stack: list[int] = []
    # A heading is active only inside its subtree and its native parent.
    headings: list[tuple[int, int]] = []
    nav_roles = {"banner", "navigation"}
    sections = {
        "region",
        "complementary",
        "group",
        "form",
        "list",
        "listbox",
        "table",
        "menu",
        "dialog",
        "generic",
    }
    masks: set[int] = set()
    scoped: set[int] = set()
    for line in safe.text.splitlines():
        depth = len(line) - len(line.lstrip("\t"))
        while stack and rows[stack[-1]].depth >= depth:
            stack.pop()
        headings = [(owner, h) for owner, h in headings if owner in stack and h in stack]
        match = frozen.ROW.fullmatch(line + " ")
        if not match:
            if MASK in line and stack:
                masks.add(stack[-1])
            continue
        _, number, role, literal, props = match.groups()
        meta = safe.nodes.get(number, {})
        if role not in frozen.ROLES or meta.get("text") != line.lstrip("\t"):
            if stack and MASK in line:
                masks.add(stack[-1])
            continue
        try:
            name = ast.literal_eval(literal.strip())
        except (ValueError, SyntaxError):
            continue
        if not isinstance(name, str):
            continue
        nav = role in nav_roles or any(rows[j].role in nav_roles for j in stack)
        section = tuple((rows[j].role, rows[j].name) for j in stack if rows[j].role != "heading")
        section += tuple(("heading", rows[h].name) for _, h in headings)
        source = meta.get("backend_id")
        key = (source if type(source) is int else number, role, name, section, props.strip())
        i = len(rows)
        if MASK in json.dumps(meta, ensure_ascii=False):
            masks.add(i)
        if sensitive_label(name) and (role in sections or role == "heading" or nav):
            scoped.add(i)
        risky = False
        state = " ".join(
            re.findall(r"\b(?:disabled|checked|selected|expanded|required): (?:True|False)\b", props)
        )
        i = len(rows)
        parent = stack[-1] if stack else None
        rows.append(Node(number, role, name, depth, key, section, parent, risky, state))
        if parent is not None:
            rows[parent].children.append(i)
        if role == "heading" and parent is not None and not nav:
            headings.append((parent, i))
        stack.append(i)

    # A sidebar/section explicitly titled by its first child heading owns the
    # adjacent content even when the AX provider makes heading and list siblings.
    # Never infer a main/root/banner-wide scope from a child label.
    for i, r in enumerate(rows):
        if r.role in sections and r.children:
            first = rows[r.children[0]]
            if first.role == "heading" and sensitive_label(first.name):
                scoped.add(i)

    # A flattened Recently Viewed heading may own sibling product controls.
    # A named native section starts a new scope.
    history_scope: set[int | None] = set()
    for i, r in enumerate(rows):
        if r.role in {"heading", "StaticText"} and re.fullmatch(
            r"recent(?:ly)? viewed(?: items| products)?", clean_ui_label(r.name)
        ):
            history_scope.add(r.parent)
            scoped.add(i)
        elif r.parent in history_scope:
            if r.role in sections and r.name and not sensitive_label(r.name):
                history_scope.discard(r.parent)
            else:
                scoped.add(i)

    for i, r in enumerate(rows):
        if r.parent in scoped:
            scoped.add(i)
        r.risky = i in masks or i in scoped
    return rows


def thumbnail(rows: list[Node], i: int) -> bool:
    return rows[i].role == "link" and any(rows[j].role in {"img", "image"} for j in rows[i].children)


def flat_cards(rows: list[Node]) -> dict[int, tuple[int, ...]]:
    """Recognize repeated sibling entity/action sequences before a broad group consumes them."""
    siblings: dict[int | None, list[int]] = {}
    for i, node in enumerate(rows):
        siblings.setdefault(node.parent, []).append(i)
    cards: dict[int, tuple[int, ...]] = {}
    catalog_actions = {"add to cart", "add to wishlist", "add to wish list", "add to compare"}
    for parent, children in siblings.items():
        if parent is not None and rows[parent].role in {"listitem", "row", "article"}:
            continue
        runs: list[tuple[int, ...]] = []
        candidate: list[int] = []

        def finish():
            if candidate and any(clean_ui_label(public_action(rows[j])) in catalog_actions for j in candidate):
                runs.append(tuple(candidate))
            candidate.clear()

        for i in children:
            node = rows[i]
            label = public_action(node)
            if thumbnail(rows, i):
                finish()
                candidate.append(i)
            elif node.role in {"link", "heading"} and node.name and not label:
                if len(candidate) != 1 or not thumbnail(rows, candidate[0]):
                    finish()
                candidate.append(i)
            elif (
                candidate
                and node.role == "form"
                and any(clean_ui_label(public_action(rows[j])) == "add to cart" for j in node.children)
            ):
                candidate.append(i)
            elif candidate and (
                node.role in {"StaticText", "LabelText", "image", "img"} or node.role in frozen.CONTROL or label
            ):
                candidate.append(i)
            else:
                finish()
        finish()
        if len(runs) >= 2:
            for run in runs:
                cards[run[0]] = run
    return cards


def aggregate(rows: list[Node]) -> list[tuple[int, tuple[int, ...]]]:
    """Consume descendants from the bottom up so nested action units never overlap."""
    groups: list[tuple[int, tuple[int, ...]]] = []
    remaining: dict[int, list[int]] = {}
    cards = flat_cards(rows)
    consumed: set[int] = set()
    for anchor, siblings in sorted(cards.items(), reverse=True):
        pending = list(reversed(siblings))
        members: list[int] = []
        while pending:
            j = pending.pop()
            members.append(j)
            pending.extend(reversed(rows[j].children))
        if consumed.isdisjoint(members):
            groups.append((anchor, tuple(members)))
            consumed.update(members)
    for i in reversed(range(len(rows))):
        if i in consumed:
            continue
        node = rows[i]
        part = [i]
        for child in node.children:
            part.extend(remaining.pop(child, ()))
        entities = [j for j in part if rows[j].role in ENTITY and rows[j].name]
        controls = [j for j in part if rows[j].role in ACTION]
        if node.role in CONTAINERS and any(e != a for e in entities for a in controls):
            groups.append((i, tuple(part)))
        else:
            remaining[i] = part
    groups.extend((j, (j,)) for part in remaining.values() for j in part)
    return sorted(groups)


class UnitPageReader(frozen.IncrementalPageReader):
    """Base unit-level action-relevant observation reader."""

    def project(self, episode, observation, nodes, url, document, turn):
        start = time.monotonic()
        safe = frozen.project_observation(observation["text"], url, nodes, episode.protected_values)
        episode.protect(safe.protected_values)
        scope = (document["frame"], document["document"], url, self.task)
        if scope != self.scope:
            self.decisions.clear()
            self.deferred.clear()
            self.more_requested = False
            self.scope = scope
        rows = parse(safe)
        groups = aggregate(rows)
        task = terms(getattr(self, "ranking_task", self.task))
        siblings = Counter((r.parent, r.role) for r in rows)
        present = set()
        ranked = []
        units = []
        values = {}
        abstracts = 0
        selected = 0
        for anchor, part in groups:
            root = rows[anchor]
            key = tuple(rows[i].key for i in part)
            if any(rows[i].risky for i in part):
                continue
            actions = {i: public_action(rows[i]) for i in part}
            values.update({i: label for i, label in actions.items() if label})
            entities = [i for i in part if rows[i].name and not actions[i] and rows[i].role in ENTITY]
            primary = next(
                (i for i in entities if rows[i].role in {"link", "heading", "cell"} and not thumbnail(rows, i)),
                None,
            )
            if primary is None:
                primary = next(iter(entities), anchor)
            node = rows[primary]
            if not node.name or actions[primary]:
                continue
            text = node.name[:120]
            overlap = len(task & terms(node.name))
            abstract = (len(part) > 1 and bool(entities)) or (
                root.role == "option" and siblings[root.parent, root.role] >= 2
            )
            units.append((primary, key, {primary: text}, abstract, bool(overlap)))
            present.add(key)
            if key in self.decisions or (key in self.deferred and not self.more_requested):
                continue
            score = 2 * overlap + int(any(rows[i].role in ACTION for i in part)) - 0.0005 * len(text) - 0.01 * len(part)
            ranked.append(
                (
                    -score,
                    anchor,
                    key,
                    dict(role=node.role, text=text, section=[v[:80] for _, v in root.section if v][-3:]),
                )
            )
        self.decisions = {k: v for k, v in self.decisions.items() if k in present}
        self.deferred.intersection_update(present)
        ranked.sort(key=lambda x: x[:2])
        batch = ranked[: frozen.MAX_BATCH]

        def fields(b):
            return [dict(v, id=i) for i, (_, _, _, v) in enumerate(b)]

        transport = getattr(self.select, "transport", None)
        if transport:
            while batch:
                messages = [
                    dict(role="system", content=frozen.SYSTEM),
                    dict(role="user", content=json.dumps(dict(task=self.task[:1000], fields=fields(batch)), ensure_ascii=False)),
                ]
                if (
                    len(
                        transport.tokenizer.apply_chat_template(
                            messages,
                            tokenize=True,
                            add_generation_prompt=True,
                            enable_thinking=False,
                            return_dict=False,
                        )
                    )
                    <= frozen.MAX_INPUT
                ):
                    break
                batch = batch[: len(batch) // 2]
        self.deferred.update(x[2] for x in ranked[len(batch) :])
        self.deferred.difference_update(x[2] for x in batch)
        self.more_requested = False
        status = "no_call"
        if batch and self.calls < frozen.MAX_CALLS:
            self.calls += 1
            self.decisions.update({x[2]: False for x in batch})
            try:
                decisions = self.select(self.task, fields(batch))
                if (
                    not isinstance(decisions, list)
                    or any(type(i) is not int or not 0 <= i < len(batch) for i in decisions)
                    or len(decisions) != len(set(decisions))
                ):
                    raise ValueError("invalid_selection")
                self.decisions.update({batch[i][2]: True for i in decisions})
                status = "reviewed"
            except (ValueError, KeyError, TypeError, OSError, IndexError):
                status = "withheld_on_error"
        elif batch:
            status = "budget_exhausted"
        for anchor, key, excerpts, abstract, relevant in units:
            if self.decisions.get(key):
                selected += 1
                for i, excerpt in excerpts.items():
                    values.setdefault(i, excerpt)
            elif abstract:
                values[anchor] = "[item: relevant_to_task]" if relevant else "[item: other]"
                abstracts += 1
        lines = [
            "\t" * r.depth + f"[{r.id}] {r.role} {values.get(i, '')!r} {r.states}".rstrip()
            for i, r in enumerate(rows)
        ]
        if self.deferred and self.calls < frozen.MAX_CALLS:
            lines.append("Additional fields await local review. Use inspect_page to review the next batch if needed.")
        self.save(
            f"page-reader-{turn}.json",
            dict(
                status=status,
                changed=len(ranked),
                fields_in_batch=len(batch) if status in ("reviewed", "withheld_on_error") else 0,
                review_calls=self.calls,
                elapsed_seconds=round(time.monotonic() - start, 4),
                abstract_units=abstracts,
                selected_units=selected,
            ),
        )
        addr = urlsplit(url)
        host = addr.hostname or ""
        if ":" in host:
            host = "[" + host + "]"
        return "\n".join(lines), f"{addr.scheme}://{host}" + (":" + str(addr.port) if addr.port else "") + "/"

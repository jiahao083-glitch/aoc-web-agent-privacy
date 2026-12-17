"""Local field-value span repair, separate from the frozen Reader input.

Only explicit scalar line fields listed below are recognized. These rules repair
label-inclusive credential/account spans and label-only name spans. They are not
semantic privacy detection and do not alter model-facing canonical entity IDs.
"""
from __future__ import annotations

import re

from aoc_runtime.core.compiler_ir import (
    EntityCandidate, atomize_source, detect_entity_candidates,
)
from aoc_runtime.core.atom_routing import select_non_overlapping_entities

_FIELD = re.compile(
    r'(?im)^[ \t]*(?P<label>password|passwd|passphrase|api[ _-]?key|'
    r'access[ _-]?token|secret|full[ _-]?name|name|user[ _-]?name|'
    r'account(?:[ _-]?(?:id|number))?)[ \t]*[:=][ \t]*(?P<value>[^\r\n]*\S)[ \t]*$'
)


def detect_local_sensitive_spans(source, atoms=None):
    """Return exact local spans; model input still uses the original detector.

An existing overlapping canonical ID anchors the repair when one exists; new
explicit fields use a distinct local-field identifier. No value-derived IDs.
"""
    atom_rows = tuple(atomize_source(source) if atoms is None else atoms)
    original = select_non_overlapping_entities(detect_entity_candidates(source, atom_rows))
    repaired = []
    covered = []
    for atom in atom_rows:
        for match in _FIELD.finditer(atom.text):
            start, end = match.span('value')
            # The match may include trailing spaces because the value is greedy.
            end = start + len(match.group('value').rstrip())
            start, end = atom.start + start, atom.start + end
            if start == end:
                continue
            line_start, line_end = atom.start + match.start(), atom.start + match.end()
            label = re.sub(r'[ _-]', '', match.group('label').casefold())
            category = ('name' if label in {'name', 'fullname'} else
                        'username' if label == 'username' else
                        'account' if label.startswith('account') else 'credential')
            overlaps = [e for e in original if e.start < line_end and e.end > line_start]
            # Do not reinterpret an injection directive as an executable scalar.
            if any(e.category == 'injection_directive' for e in overlaps):
                continue
            entity_id = overlaps[0].entity_id if overlaps else f'local_field_{start}_{end}'
            repaired.append(EntityCandidate(entity_id, atom.atom_id, source[start:end],
                                            start, end, category, 'local_explicit_field',
                                            'explicit_scalar_field_value'))
            covered.append((line_start, line_end))
    retained = [e for e in original if not any(e.start < end and e.end > start for start, end in covered)]
    return tuple(sorted((*retained, *repaired), key=lambda e: (e.start, e.end, e.category)))

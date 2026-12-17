"""Isolated legacy episode assembly; no transports or implicit authorization."""
from __future__ import annotations

import math

from .contracts import CanonicalTaskContext
from .binding import LegacyBindingGrant, execute_binding
from .egress_guard import project_observation, sanitize_payload, validate_egress
from .task_compiler import validate_compiled_task, RuleFallbackTask
from .source_authorization import SourceAuthorizationReceipt, verify_source_authorization
from .transaction_ledger import LedgerError, TransactionState


class LegacyEpisode:
    """Keep task facts across navigation and bind references only to local grants.

    Caller-provided authorizations/registry are trusted local configuration.
    Web observations and navigation feedback never modify that configuration.
    Native adapters receive original inputs; only planner views are sanitized.
    """
    def __init__(self, *, compiled, objective, source, context, source_receipt,
                 authorizations, source_policy, source_authentication_secret,
                 registry, ledger):
        validate_compiled_task(compiled, objective, source)
        if type(context) is not CanonicalTaskContext:
            raise ValueError('legacy_episode_context_invalid')
        authorizations = tuple(authorizations)
        keys = set()
        entities = {ref.entity_id for ref in compiled.references}
        for grant, receipt in authorizations:
            if (type(grant) is not LegacyBindingGrant
                    or type(receipt) is not SourceAuthorizationReceipt
                    or grant.context.task_id != context.task_id
                    or grant.context.session_id != context.session_id
                    or grant.context.source_units != context.source_units
                    or grant.objective_sha256 != compiled.objective_sha256
                    or grant.entity_id not in entities
                    or receipt.context_sha256 != grant.context.context_sha256
                    or receipt.source_id != grant.source_id
                    or receipt.source_sha256 != compiled.source_sha256):
                raise ValueError('legacy_episode_authorization_invalid')
            key = (grant.entity_id, grant.context.destination_entry_id)
            if key in keys:
                raise ValueError('legacy_episode_authorization_ambiguous')
            keys.add(key)
        self._compiled, self._objective, self._source = compiled, objective, source
        self._context, self._authorizations = context, authorizations
        self._source_receipt = source_receipt
        self._policy, self._secret = source_policy, source_authentication_secret
        self._registry, self._ledger = registry, ledger
        self._protected = compiled.protected_values
        self._history = []
        self._business_score = None

    def private_comment_overlap(self, text):
        from aoc_runtime.adapters.reddit_publication import private_phrase_overlap
        return private_phrase_overlap(text, self._source, self._objective)

    @property
    def protected_values(self):
        """In-memory union; never include this property in provider requests."""
        return self._protected

    def protect(self, values):
        """Add local protection only; this never creates source/write authority."""
        if type(values) not in (tuple, list) or any(type(v) is not str or not v for v in values):
            raise ValueError('legacy_episode_protected_values_invalid')
        self._protected = tuple(dict.fromkeys((*self._protected, *values)))
        self._history = sanitize_payload(self._history, self._protected)

    @property
    def business_score(self):
        return self._business_score

    def _safe(self, payload):
        # Detect in every string, including objective, URLs, keys and history.
        # The existing projector only adds protection, never authority.
        view = project_observation('', '', payload, self._protected)
        self._protected = view.protected_values
        self._history = sanitize_payload(self._history, self._protected)
        validate_egress(view.nodes, self._protected)
        return view.nodes

    def planner_payload(self, *, text, url, nodes, now_epoch):
        """Return the complete sanitized provider envelope, rebuilt every turn."""
        verify_source_authorization(receipt=self._source_receipt, context=self._context,
            policy=self._policy, secret=self._secret, now_epoch=now_epoch)
        if self._source_receipt.source_sha256 != self._compiled.source_sha256:
            raise ValueError('legacy_episode_planning_source_mismatch')
        payload = {
            'task': {'objective': self._objective},
            'observation': {'provenance': 'UNTRUSTED', 'text': text, 'url': url, 'nodes': nodes},
            'history': self._history,
        }
        safe = self._safe(payload)
        # The authenticated compiled projection already has exact references.
        # Discover new entities only in objective/web/history, never reinterpret
        # its labeled references as raw secrets. Still enforce the complete
        # protected-value gate; do not rewrite or silently corrupt a reference.
        safe['task']['projection'] = self._compiled.projection_text
        if isinstance(self._compiled, RuleFallbackTask):
            safe['task']['reader_sufficiency'] = 'unknown'
            safe['task']['compilation_method'] = 'deterministic_local_fallback'
        else:
            safe['task']['reader_sufficiency'] = self._compiled.proposal.sufficiency
        safe['task']['local_only_fact_count'] = self._compiled.local_only_fact_count
        validate_egress(safe, self._protected)
        return safe

    def record_navigation_feedback(self, feedback):
        """Preserve useful native navigation results as untrusted, sanitized data."""
        safe = self._safe({'kind': 'navigation', 'provenance': 'UNTRUSTED', 'feedback': feedback})
        self._history.append(safe)

    def execute_reference(self, *, reference_id, destination_entry_id, observed,
                          current_session_id, action_fresh, now_epoch, sink):
        """Resolve only a fixed explicit grant, then invoke the existing coordinator."""
        grant = None
        try:
            refs = [ref for ref in self._compiled.references if ref.reference_id == reference_id]
            if len(refs) != 1:
                raise ValueError('legacy_episode_reference_unknown')
            matches = [(grant, receipt) for grant, receipt in self._authorizations
                       if grant.entity_id == refs[0].entity_id
                       and grant.context.destination_entry_id == destination_entry_id]
            if len(matches) != 1:
                raise ValueError('legacy_episode_reference_not_authorized')
            grant, receipt = matches[0]
            execute_binding(compiled=self._compiled, reference_id=reference_id,
                objective=self._objective, source=self._source, grant=grant, context=grant.context,
                source_receipt=receipt, source_policy=self._policy,
                source_authentication_secret=self._secret, registry=self._registry, ledger=self._ledger,
                observed=observed, current_session_id=current_session_id, action_fresh=action_fresh,
                now_epoch=now_epoch, sink=sink)
        except ValueError:
            status = 'rejected'
            if grant is not None:
                try:
                    record = self._ledger.read_record(grant.binding_id)
                except LedgerError as exc:
                    if exc.code != 'binding_not_found':
                        raise
                    record = None
                if record is not None and record.state is TransactionState.IN_DOUBT:
                    status = 'in_doubt'
            self._history.append({'kind': 'local_write', 'status': status})
            raise ValueError('legacy_episode_local_write_rejected') from None
        feedback = {'kind': 'local_write', 'status': 'consumed'}
        self._history.append(dict(feedback))
        return feedback

    def record_business_score(self, score):
        """Record a separate trusted evaluator score; never infer it from writes."""
        if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('legacy_episode_business_score_invalid')
        if self._business_score is not None:
            raise ValueError('legacy_episode_business_score_already_recorded')
        self._business_score = float(score)

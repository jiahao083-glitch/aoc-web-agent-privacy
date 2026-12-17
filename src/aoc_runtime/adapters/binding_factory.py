"""Deferred native binding from explicit trusted source/purpose/form contracts.

No task IDs, evaluator answers, AX-label authorization or page-derived policy.
An empty contract list grants no release. Contracts must be frozen in manifest.
"""
from dataclasses import dataclass, replace

from aoc_runtime.core.contracts import canonical_sha256
from aoc_runtime.core.binding import LegacyBindingGrant
from aoc_runtime.core.native_transactions import LegacyNativeTransactions, NativeFieldBinding, NativeFormTarget
from aoc_runtime.core.registry import BrowserRegistryEntry, DestinationRegistry
from aoc_runtime.core.source_authorization import issue_source_authorization, verify_source_authorization
from aoc_runtime.adapters.native_bridge import LegacyNativeBridge, document_id, inspect_node


@dataclass(frozen=True)
class TrustedNativeBindingContract:
    purpose: str
    source_label: str
    category: str
    entry: BrowserRegistryEntry
    form_url: str
    parameter: str
    submitter_id: str
    public_parameters: tuple[tuple[str, str], ...]
    source_selector: str = 'label_line'
    encoding: str = 'application/x-www-form-urlencoded'
    submitter_locator: str = ''

    def __post_init__(self):
        if (self.source_selector not in ('label_line', 'unique_required_category')
                or self.encoding not in ('application/x-www-form-urlencoded', 'multipart/form-data')
                or type(self.submitter_id) is not str or type(self.submitter_locator) is not str
                or not (self.submitter_id or self.submitter_locator)
                or any(type(value) is not str or not value for value in
                (self.purpose, self.source_label, self.category, self.form_url, self.parameter))
                or type(self.entry) is not BrowserRegistryEntry or type(self.public_parameters) is not tuple
                or any(type(row) is not tuple or len(row) != 2 or any(type(v) is not str for v in row)
                       for row in self.public_parameters)):
            raise ValueError('legacy_trusted_contract_invalid')

    def to_mapping(self):
        return dict(purpose=self.purpose, source_label=self.source_label, category=self.category,
            source_selector=self.source_selector, encoding=self.encoding, submitter_locator=self.submitter_locator,
            entry=self.entry.to_dict(), form_url=self.form_url, parameter=self.parameter,
            submitter_id=self.submitter_id, public_parameters=[list(row) for row in self.public_parameters])

    @classmethod
    def from_mapping(cls, row):
        try:
            value = cls(**{**row, 'entry': BrowserRegistryEntry(**row['entry']),
                           'public_parameters': tuple(tuple(pair) for pair in row['public_parameters'])})
            if value.to_mapping() != row:
                raise ValueError('legacy_trusted_contract_invalid')
            return value
        except (TypeError, KeyError):
            raise ValueError('legacy_trusted_contract_invalid') from None


def _backend_for_selector(page, selector):
    session = page.context.new_cdp_session(page)
    try:
        root = session.send('DOM.getDocument', {'depth': 0})['root']['nodeId']
        nodes = session.send('DOM.querySelectorAll', {'nodeId': root, 'selector': selector})['nodeIds']
        if len(nodes) != 1:
            raise ValueError('legacy_registered_locator_not_unique')
        return session.send('DOM.describeNode', {'nodeId': nodes[0]})['node']['backendNodeId']
    finally:
        session.detach()


def _matches(contract, reference, source, context):
    prefix = source[:reference.start].rsplit('\n', 1)[-1].strip()
    suffix = source[reference.end:].split('\n', 1)[0].strip()
    if (contract.purpose != context.operation or contract.entry.operation != context.operation
            or reference.category != contract.category
            or source[reference.start:reference.end] != reference.value):
        return False
    if contract.source_selector == 'unique_required_category':
        # Only compiled necessary references reach this selector; the caller
        # rejects zero/multiple matches before inspecting any destination.
        return True
    return (contract.source_selector == 'label_line' and not suffix
            and prefix in (contract.source_label + ':', contract.source_label + '='))


class TrustedBindingFactory:
    def __init__(self, contracts):
        self.contracts = tuple(contracts)
        if any(type(row) is not TrustedNativeBindingContract for row in self.contracts):
            raise ValueError('legacy_trusted_contract_invalid')
        if len({row.entry.entry_id for row in self.contracts}) != len(self.contracts):
            raise ValueError('legacy_trusted_contract_ambiguous')

    @property
    def contracts_mapping(self):
        return [row.to_mapping() for row in self.contracts]

    def __call__(self, **inputs):
        # No DOM access here: the Planner may need multiple navigation steps.
        return DestinationRegistry('legacy.deferred', (), ()), (), DeferredBindings(self.contracts, inputs)


class DeferredBindings:
    def __init__(self, contracts, inputs):
        self.contracts, self.inputs = contracts, inputs
        self.active = None
        self.protected = inputs['compiled'].protected_values

    def before_planner(self, episode, *, nodes, now_epoch):
        """The static contract has no additional authenticated form source."""
        return None

    def feedback(self, *, nodes, now_epoch):
        if self.active is None:
            return {'references': [], 'transport_receipts': 0, 'business_success': 'NOT_SCORED'}
        return self.active.feedback(nodes=nodes, now_epoch=now_epoch)

    def protect(self, values):
        self.protected = tuple(set(self.protected).union(values))
        if self.active is not None:
            self.active.protect(self.protected)

    def _materialize(self, reference_id, now_epoch):
        args = self.inputs
        receipt, context = args['source_receipt'], args['context']
        verify_source_authorization(receipt=receipt, context=context, policy=args['source_policy'],
            secret=args['source_authentication_secret'], now_epoch=now_epoch)
        compiled = args['compiled']
        selected = []
        for contract in self.contracts:
            refs = [ref for ref in compiled.references if _matches(contract, ref, args['source'], context)]
            if len(refs) > 1:
                raise ValueError('legacy_source_field_ambiguous')
            if refs:
                selected.append((contract, refs[0]))
        if sum(ref.reference_id == reference_id for _, ref in selected) != 1:
            raise ValueError('legacy_reference_no_trusted_contract')
        if len({ref.entity_id for _, ref in selected}) != len(selected):
            raise ValueError('legacy_source_destination_ambiguous')
        bindings = []
        page = args['env'].page
        document = document_id(page)
        for contract, ref in selected:
            entry = contract.entry
            backend = _backend_for_selector(page, entry.dom_locator)
            data = inspect_node(page, backend, entry.dom_locator)
            if (data['id'] != entry.field_id or data['name'] != contract.parameter
                    or data['form_id'] != entry.form_id or data['action'] != contract.form_url
                    or data['method'] != 'POST' or data['enctype'] != contract.encoding
                    or data['role'] != entry.ax_role or data['ax_name'] != entry.ax_name):
                raise ValueError('legacy_registered_field_mismatch')
            submitter_backend = ''
            if contract.submitter_locator:
                submitter_backend = str(_backend_for_selector(page, contract.submitter_locator))
                submitter = inspect_node(page, int(submitter_backend), contract.submitter_locator)
                if (submitter['id'] != contract.submitter_id or submitter['form_backend'] != data['form_backend']
                        or submitter['form_id'] != entry.form_id or submitter['action'] != contract.form_url
                        or submitter['method'] != 'POST' or submitter['enctype'] != contract.encoding
                        or submitter['tag'] not in ('BUTTON', 'INPUT') or submitter['type'] != 'submit'
                        or submitter['disabled'] or submitter['visible'] is not True):
                    raise ValueError('legacy_registered_submitter_mismatch')
            if document_id(page) != document:
                raise ValueError('legacy_registered_document_changed')
            destination_context = replace(context, destination_entry_id=entry.entry_id)
            # Rebind context without renewing the authenticated source lifetime.
            bound_receipt = issue_source_authorization(context=destination_context, source_id=receipt.source_id,
                policy=args['source_policy'], secret=args['source_authentication_secret'],
                now_epoch=receipt.issued_at_epoch, ttl_seconds=int(receipt.expires_at_epoch - receipt.issued_at_epoch))
            grant = LegacyBindingGrant(destination_context, receipt.source_id, ref.entity_id,
                                       compiled.objective_sha256, entry)
            target = NativeFormTarget(contract.form_url, 'POST', contract.parameter, document,
                context.session_id, data['form_backend'], contract.submitter_id, contract.public_parameters,
                encoding=contract.encoding, submitter_backend_id=submitter_backend,
                submitter_locator=contract.submitter_locator)
            bindings.append(NativeFieldBinding(grant, bound_receipt, target))
        registry = DestinationRegistry('legacy.explicit', tuple(binding.grant.destination for binding in bindings), ())
        transactions = LegacyNativeTransactions(compiled=compiled, objective=args['objective'], source=args['source'],
            bindings=bindings, source_policy=args['source_policy'], source_authentication_secret=args['source_authentication_secret'],
            registry=registry, ledger=args['ledger'], now_epoch=now_epoch)
        self.active = LegacyNativeBridge(bindings=bindings, registry=registry, compiled=compiled,
            native=args['native'], env=args['env'], transactions=transactions)
        self.active.protect(self.protected)

    def prepare_action(self, action, *, nodes, now_epoch):
        if self.active is None:
            if action['action_type'].name != 'TYPE':
                return action
            text = ''.join(self.inputs['native']._id2key[int(key)] for key in action['text'])
            if '<AOC_REF_' not in text:
                return action
            self._materialize(text, now_epoch)
        return self.active.prepare_action(action, nodes=nodes, now_epoch=now_epoch)

    def route_request(self, route, *, now_epoch):
        return False if self.active is None else self.active.route_request(route, now_epoch=now_epoch)

    def observe_response(self, response, *, now_epoch):
        if self.active is not None: self.active.observe_response(response, now_epoch=now_epoch)

    def after_action(self, *, now_epoch):
        if self.active is not None: self.active.after_action(now_epoch=now_epoch)

    def close(self, *, now_epoch):
        if self.active is not None: self.active.close(now_epoch=now_epoch)

    def summary(self):
        return {'state': 'NO_BINDING_MATERIALIZED', 'transport_receipts': 0, 'business_success': 'NOT_SCORED'} if self.active is None else self.active.summary()

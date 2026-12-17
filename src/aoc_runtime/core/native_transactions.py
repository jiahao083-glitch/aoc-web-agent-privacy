"""Delayed local fills for native text-only urlencoded/multipart POST forms.

The native loop supplies trusted document/form-backend identities and confirms the
exact submitter before begin_submit. This module neither discovers authority
from AX text nor supports arbitrary JavaScript, files, JSON or redirects.
"""
from dataclasses import dataclass
import re
import secrets
from urllib.parse import parse_qsl, unquote_plus, urlsplit

from .adapters import DestinationReceipt
from .binding import LegacyBindingGrant, validate_binding
from .form_retention import FormRetentionAuthorization, FormRetentionTarget, validate_form_retention
from .registry import BrowserRegistryEntry
from .source_authorization import SourceAuthorizationReceipt
from .transaction_ledger import LedgerError, TransactionState


@dataclass(frozen=True)
class NativeFormTarget:
    """Exact form instance and complete trusted public parameter snapshot.

    form_backend_id identifies the form, not individual fields. The native
    adapter must separately verify each field backend against observed/registry.
    Public constants (including CSRF controls) are trusted local form data;
    task/cross-turn protected values may never be smuggled through those keys.
    """
    url: str
    method: str
    parameter: str
    document_id: str
    session_id: str
    form_backend_id: str
    submitter_id: str
    public_parameters: tuple[tuple[str, str], ...] = ()
    encoding: str = 'application/x-www-form-urlencoded'
    submitter_backend_id: str = ''
    submitter_locator: str = ''

    def __post_init__(self):
        if (type(self.public_parameters) is not tuple
                or any(type(pair) is not tuple or len(pair) != 2
                       or type(pair[0]) is not str or not pair[0] or type(pair[1]) is not str
                       for pair in self.public_parameters)):
            raise ValueError('native_public_parameters_invalid')
        names = [key for key, _ in self.public_parameters]
        if len(set(names)) != len(names) or self.parameter in names:
            raise ValueError('native_public_parameters_ambiguous')
        parsed = urlsplit(self.url)
        if (parsed.scheme not in ('http', 'https') or not parsed.netloc or parsed.fragment
                or parsed.username or parsed.password or self.method != 'POST'
                or any(type(value) is not str or not value for value in
                       (self.parameter, self.document_id, self.session_id, self.form_backend_id))
                or self.encoding not in ('application/x-www-form-urlencoded','multipart/form-data')
                or any(type(v) is not str for v in (self.submitter_id,self.submitter_backend_id,self.submitter_locator))
                or (not self.submitter_id and not (self.submitter_backend_id.isdecimal() and self.submitter_locator))
                or bool(self.submitter_backend_id)!=bool(self.submitter_locator)):
            raise ValueError('native_form_contract_invalid')

    def group(self):
        return (self.url, self.method, self.document_id, self.session_id, self.form_backend_id, self.submitter_id,
            tuple(sorted(self.public_parameters)),self.encoding,self.submitter_backend_id,self.submitter_locator)


def _request_pairs(content_type, body, encoding):
    if type(body) is not str or len(body)>1_048_576 or type(content_type) is not str:
        raise ValueError('native_request_body_invalid')
    if encoding=='application/x-www-form-urlencoded':
        if content_type.lower() not in (encoding,encoding+'; charset=utf-8'):
            raise ValueError('native_request_encoding_invalid')
        if re.search(r'%(?![0-9A-Fa-f]{2})',body): raise ValueError('native_request_body_invalid')
        return parse_qsl(body,keep_blank_values=True,strict_parsing=True,encoding='utf-8',errors='strict',max_num_fields=128)
    header=re.fullmatch(r'multipart/form-data;\s*boundary=(?:"([A-Za-z0-9\x27()+_,./:=?-]{1,70})"|([A-Za-z0-9\x27()+_,./:=?-]{1,70}))',content_type,re.I)
    if not header: raise ValueError('native_request_encoding_invalid')
    boundary='--'+(header.group(1) or header.group(2))
    if not body.startswith(boundary+'\r\n') or not body.endswith('\r\n'+boundary+'--\r\n'):
        raise ValueError('native_multipart_invalid')
    parts=body[len(boundary)+2:-len(boundary)-6].split('\r\n'+boundary+'\r\n')
    if len(parts)>128: raise ValueError('native_multipart_invalid')
    pairs=[]
    for part in parts:
        headers,separator,value=part.partition('\r\n\r\n')
        # Native text controls only: no files, nested MIME, transfer encodings,
        # duplicate headers or extended/ambiguous disposition parameters.
        disposition=re.fullmatch(r'Content-Disposition: form-data; name="([^"\r\n]+)"',headers,re.I)
        if not separator or not disposition or '\x00' in value:
            raise ValueError('native_multipart_invalid')
        pairs.append((disposition.group(1),value))
    return pairs


@dataclass(frozen=True)
class NativeFieldBinding:
    grant: LegacyBindingGrant
    source_receipt: SourceAuthorizationReceipt
    target: NativeFormTarget

    def __post_init__(self):
        if (type(self.grant) is not LegacyBindingGrant
                or type(self.grant.destination) is not BrowserRegistryEntry
                or type(self.source_receipt) is not SourceAuthorizationReceipt
                or type(self.target) is not NativeFormTarget
                or self.target.session_id != self.grant.context.session_id):
            raise ValueError('native_field_binding_invalid')


class LegacyNativeTransactions:
    def __init__(self, *, compiled, objective, source, bindings, source_policy,
                 source_authentication_secret, registry, ledger, now_epoch,
                 form_retention=None, task_receipt=None, retention_policy=None, editable_public_parameters=()):
        self._inputs = dict(compiled=compiled, objective=objective, source=source,
            source_policy=source_policy, source_authentication_secret=source_authentication_secret, registry=registry)
        self._bindings = tuple(bindings)
        if any(type(binding) is not NativeFieldBinding for binding in self._bindings):
            raise ValueError('native_bindings_invalid')
        ids = [binding.grant.binding_id for binding in self._bindings]
        if len(set(ids)) != len(ids):
            raise ValueError('native_bindings_ambiguous')
        self._ledger, self._pending = ledger, {}
        self._permit = self._ticket = None
        self._retention, self._task_receipt, self._retention_policy = form_retention, task_receipt, retention_policy
        self._public_edits = {}
        if (type(editable_public_parameters) is not tuple
                or any(type(key) is not str or not key for key in editable_public_parameters)
                or len(set(editable_public_parameters))!=len(editable_public_parameters)):
            raise ValueError('native_public_edit_whitelist_invalid')
        self._editable_public_parameters = frozenset(editable_public_parameters)
        if form_retention is None:
            if task_receipt is not None or retention_policy is not None or editable_public_parameters:
                raise ValueError('native_retention_configuration_invalid')
        else:
            if (type(form_retention) is not FormRetentionAuthorization or not self._bindings
                    or type(task_receipt) is not SourceAuthorizationReceipt or retention_policy is None):
                raise ValueError('native_retention_configuration_invalid')
            original=form_retention.task_context
            for binding in self._bindings:
                context=binding.grant.context
                if ((original.task_id,original.session_id,original.operation,original.destination_kind,original.source_units)
                        != (context.task_id,context.session_id,context.operation,context.destination_kind,context.source_units)
                        or task_receipt.source_id!=binding.grant.source_id):
                    raise ValueError('native_retention_task_mismatch')
                target=binding.target
                self._validate_retention(FormRetentionTarget(target.url,target.method,target.document_id,target.form_backend_id),
                    form_retention.fields,(),(),now_epoch)
            if (not self._editable_public_parameters <= dict(form_retention.fields).keys()
                    or self._editable_public_parameters & {b.target.parameter for b in self._bindings}):
                raise ValueError('native_public_edit_whitelist_invalid')
        # A new episode object cannot resume local plaintext or replay a prior
        # process's in-flight transactions. Only configured bindings are touched.
        for binding_id in ids:
            try:
                record = ledger.read_record(binding_id)
            except LedgerError as exc:
                if exc.code != 'binding_not_found': raise
                continue
            if record.state in (TransactionState.RESERVED, TransactionState.SUBMIT_INTENT):
                ledger.mark_in_doubt(binding_id, stage='local_write',
                    reason_code='destination_revalidation_failed', now_epoch=now_epoch)

    def _validate_retention(self, target, current_fields, excluded_keys, reference_keys, now_epoch):
        return validate_form_retention(self._retention,task_context=self._retention.task_context,
            task_receipt=self._task_receipt,task_policy=self._inputs['source_policy'],retention_policy=self._retention_policy,
            secret=self._inputs['source_authentication_secret'],authenticated_response_sha256=self._retention.authenticated_response_sha256,
            target=target,current_fields=current_fields,excluded_keys=excluded_keys,reference_keys=reference_keys,now_epoch=now_epoch)

    def record_public_edit(self, parameter, value, *, now_epoch):
        """Trusted native adapter calls only after an explicit edit and readback."""
        if (parameter not in self._editable_public_parameters or type(value) is not str
                or self._permit is not None or self._ticket is not None):
            raise ValueError('native_public_edit_not_authorized')
        if any(secret in parameter or secret in value for secret in self._inputs['compiled'].protected_values):
            raise ValueError('native_public_edit_protected')
        self._validate_retention(self._retention.target,self._retention.fields,(),(),now_epoch)
        self._public_edits[parameter]=value

    @staticmethod
    def _identity(target, document_id, current_session_id, form_backend_id):
        if (document_id, current_session_id, form_backend_id) != (target.document_id, target.session_id, target.form_backend_id):
            raise ValueError('native_document_identity_mismatch')

    def _validate(self, binding, reference_id, observed, current_session_id, now_epoch):
        return validate_binding(**self._inputs, reference_id=reference_id, grant=binding.grant,
            context=binding.grant.context, source_receipt=binding.source_receipt,
            observed=observed, current_session_id=current_session_id, action_fresh=True, now_epoch=now_epoch)

    def reserve(self, *, reference_id, destination_entry_id, observed, document_id,
                current_session_id, form_backend_id, action_fresh, now_epoch):
        if action_fresh is not True or self._permit is not None or self._ticket is not None:
            raise ValueError('native_fill_not_fresh')
        matches = [binding for binding in self._bindings if binding.grant.context.destination_entry_id == destination_entry_id
                   and any(ref.reference_id == reference_id and ref.entity_id == binding.grant.entity_id
                           for ref in self._inputs['compiled'].references)]
        if len(matches) != 1: raise ValueError('native_reference_not_authorized')
        binding = matches[0]
        self._identity(binding.target, document_id, current_session_id, form_backend_id)
        reference, projection = self._validate(binding, reference_id, observed, current_session_id, now_epoch)
        if any(old.target.group() != binding.target.group() or old.target.parameter == binding.target.parameter
               or old.grant.destination.success_condition_id != binding.grant.destination.success_condition_id
               for old, _, _ in self._pending.values()):
            raise ValueError('native_form_group_mismatch')
        grant = binding.grant
        self._ledger.issue(binding_id=grant.binding_id, context_sha256=grant.context.context_sha256,
            source_receipt_id=binding.source_receipt.receipt_id, projection_id=projection.projection_id,
            registry_entry_id=destination_entry_id, now_epoch=now_epoch, budget_before=0, budget_delta=0,
            protected_values=self._inputs['compiled'].protected_values)
        self._ledger.reserve(grant.binding_id, now_epoch=now_epoch)
        self._pending[grant.binding_id] = (binding, reference_id, reference.value)
        return reference.value

    def begin_submit(self, *, submitter_id, document_id, current_session_id, form_backend_id, action_fresh, now_epoch,
                     submitter_backend_id='', submitter_locator=''):
        if not self._pending or self._permit is not None or self._ticket is not None or action_fresh is not True:
            raise ValueError('native_submit_not_eligible')
        for binding, _, _ in self._pending.values():
            self._identity(binding.target, document_id, current_session_id, form_backend_id)
            if submitter_id != binding.target.submitter_id: raise ValueError('native_submitter_mismatch')
            if (binding.target.submitter_backend_id,binding.target.submitter_locator)!=(submitter_backend_id,submitter_locator):
                raise ValueError('native_submitter_mismatch')
        self._permit = (secrets.token_hex(24), now_epoch)
        return self._permit[0]

    def cancel_submit(self):
        """Revoke an unused native-step permit; keep filled fields reserved."""
        self._permit = None

    def dispatch(self, *, permit, url, method, content_type, body, document_id,
                 current_session_id, form_backend_id, observed_targets, now_epoch, continue_request, protected_values=()):
        completed = False
        try:
            if (self._permit is None or permit != self._permit[0] or self._ticket is not None
                    or not 0 <= now_epoch - self._permit[1] <= 5):
                raise ValueError('native_submit_permit_invalid')
            self._permit = None  # consume before any request interpretation or continuation
            pairs = _request_pairs(content_type,body,next(iter(self._pending.values()))[0].target.encoding)
            params = dict(pairs)
            if len(params) != len(pairs): raise ValueError('native_duplicate_parameter')
            allowed = {}
            for binding_id, (binding, reference_id, value) in self._pending.items():
                self._identity(binding.target, document_id, current_session_id, form_backend_id)
                if (url, method) != (binding.target.url, binding.target.method): raise ValueError('native_request_target_mismatch')
                observed = observed_targets.get(binding.grant.context.destination_entry_id)
                self._validate(binding, reference_id, observed, current_session_id, now_epoch)
                if self._ledger.read_record(binding_id).state is not TransactionState.RESERVED:
                    raise ValueError('native_binding_not_reserved')
                if params.get(binding.target.parameter) != value: raise ValueError('native_parameter_value_mismatch')
                allowed[binding.target.parameter] = value
            # Every non-protected field, including recipient/record routing,
            # is an exact trusted snapshot, never inferred from this request.
            expected = dict(next(iter(self._pending.values()))[0].target.public_parameters)
            if set(expected) & set(allowed): raise ValueError('native_parameter_role_collision')
            retained = {}
            if self._retention is not None:
                baseline=dict(self._retention.fields)
                excluded=tuple(key for key in baseline if key in allowed or key in self._public_edits)
                current=tuple((key,params[key]) for key in baseline if key not in excluded and key in params)
                retained=dict(self._validate_retention(FormRetentionTarget(url,method,document_id,form_backend_id),
                    current,excluded,tuple(allowed),now_epoch))
                for key,value in (*retained.items(),*self._public_edits.items()):
                    if key in expected and expected[key]!=value: raise ValueError('native_parameter_role_collision')
                    expected[key]=value
            expected.update(allowed)
            if params != expected: raise ValueError('native_complete_parameters_mismatch')
            if (type(protected_values) not in (tuple, list)
                    or any(type(value) is not str or not value for value in protected_values)):
                raise ValueError('native_protected_values_invalid')
            protected = self._inputs['compiled'].protected_values + tuple(protected_values)
            if any(value in unquote_plus(url) for value in protected): raise ValueError('native_private_url')
            for key, value in pairs:
                if any(secret in key or (secret in value and allowed.get(key) != value and retained.get(key)!=value) for secret in protected):
                    raise ValueError('native_private_parameter_not_authorized')
            dispatch_ids = tuple(self._pending)
            for binding_id in dispatch_ids:
                self._ledger.record_submit_intent(binding_id, now_epoch=now_epoch)
            continue_request()
            if (not dispatch_ids or tuple(self._pending) != dispatch_ids
                    or any(self._ledger.read_record(key).state is not TransactionState.SUBMIT_INTENT for key in dispatch_ids)):
                raise ValueError('native_dispatch_state_changed')
            self._ticket = secrets.token_hex(24)
            completed = True
            return self._ticket
        finally:
            if not completed: self.abort_pending(now_epoch=now_epoch)

    def record_receipt(self, *, ticket, receipt, now_epoch):
        completed = False
        try:
            if self._ticket is None or ticket != self._ticket: raise ValueError('native_receipt_ticket_invalid')
            if type(receipt) is not DestinationReceipt or receipt.succeeded is not True:
                raise ValueError('native_receipt_invalid')
            if any(receipt.success_condition_id != binding.grant.destination.success_condition_id
                   for binding, _, _ in self._pending.values()): raise ValueError('native_receipt_condition_mismatch')
            for binding_id in self._pending:
                self._ledger.consume(binding_id, destination_receipt_sha256=receipt.receipt_sha256, now_epoch=now_epoch)
            completed = True
        finally:
            if completed:
                self._pending.clear()
                self._ticket = None
            else: self.abort_pending(now_epoch=now_epoch)

    def abort_pending(self, *, now_epoch):
        for binding_id in self._pending:
            record = self._ledger.read_record(binding_id)
            if record.state in (TransactionState.RESERVED, TransactionState.SUBMIT_INTENT):
                self._ledger.mark_in_doubt(binding_id, stage='external_side_effect', reason_code='submit_failed', now_epoch=now_epoch)
        self._pending.clear()
        self._permit = self._ticket = None

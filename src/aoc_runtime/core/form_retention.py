"""In-memory authority to retain exact authenticated form fields unchanged.

Only a trusted site adapter may call the issuer, after authenticating the account
response and capturing its original form. A webpage claim or outgoing request is
not evidence for issuance. This component neither fetches nor persists values.
"""
from dataclasses import asdict, dataclass, field
from urllib.parse import urlsplit

from .contracts import CanonicalTaskContext, SourceUnit, canonical_json_bytes, require_sha256
from .source_authorization import (
    SourceAuthorizationReceipt, issue_source_authorization, verify_source_authorization,
)


@dataclass(frozen=True)
class FormRetentionTarget:
    url: str
    method: str
    document_id: str
    form_backend_id: str

    def __post_init__(self):
        parsed = urlsplit(self.url)
        if (parsed.scheme not in ('http', 'https') or not parsed.netloc
                or parsed.username or parsed.password or parsed.fragment or self.method != 'POST'
                or any(type(v) is not str or not v for v in (self.document_id, self.form_backend_id))):
            raise ValueError('form_retention_target_invalid')


@dataclass(frozen=True)
class FormRetentionAuthorization:
    task_context: CanonicalTaskContext
    task_receipt_id: str
    authenticated_response_sha256: str
    target: FormRetentionTarget
    fields: tuple[tuple[str, str], ...] = field(repr=False)
    receipt: SourceAuthorizationReceipt


def _fields(values):
    if (type(values) is not tuple or any(type(row) is not tuple or len(row) != 2
            or type(row[0]) is not str or not row[0] or type(row[1]) is not str for row in values)
            or len({row[0] for row in values}) != len(values)):
        raise ValueError('form_retention_fields_invalid')
    return values


def _context(task_context, task_receipt_id, response_sha256, target, fields):
    if type(task_context) is not CanonicalTaskContext or type(target) is not FormRetentionTarget:
        raise ValueError('form_retention_scope_invalid')
    require_sha256(response_sha256, 'form_retention_response_invalid')
    require_sha256(task_receipt_id, 'form_retention_task_receipt_invalid')
    snapshot = dict(task_context=task_context.to_dict(), task_receipt_id=task_receipt_id,
        authenticated_response_sha256=response_sha256, target=asdict(target), fields=sorted(_fields(fields)))
    unit = SourceUnit.from_text(source_id='form.retention', membership='trusted.local.form',
        text=canonical_json_bytes(snapshot).decode('utf-8'))
    return CanonicalTaskContext(task_context.task_id, task_context.session_id, task_context.operation,
        'browser', task_context.destination_entry_id, (unit,))


def issue_form_retention(*, task_context, task_receipt, task_policy, retention_policy, secret,
                         authenticated_response_sha256, target, fields, now_epoch,
                         ttl_seconds, trusted_source_verified):
    """Trusted-adapter-only issuer; the explicit flag is an assertion, not proof.

    The caller must verify the response belongs to the authenticated current
    account and bind its original form/target before calling. Never call this
    function with a request-body-derived baseline or planner/page assertions.
    """
    if trusted_source_verified is not True:
        raise ValueError('form_retention_source_not_verified')
    verify_source_authorization(receipt=task_receipt, context=task_context,
        policy=task_policy, secret=secret, now_epoch=now_epoch)
    if type(ttl_seconds) is not int or ttl_seconds <= 0 or now_epoch + ttl_seconds > task_receipt.expires_at_epoch:
        raise ValueError('form_retention_exceeds_task_expiry')
    context = _context(task_context, task_receipt.receipt_id, authenticated_response_sha256, target, fields)
    receipt = issue_source_authorization(context=context, source_id='form.retention',
        policy=retention_policy, secret=secret, now_epoch=now_epoch, ttl_seconds=ttl_seconds)
    return FormRetentionAuthorization(task_context, task_receipt.receipt_id,
        authenticated_response_sha256, target, fields, receipt)


def validate_form_retention(authorization, *, task_context, task_receipt, task_policy,
                            retention_policy, secret, authenticated_response_sha256,
                            target, current_fields, now_epoch, excluded_keys=(), reference_keys=()):
    """Authorize only the exact candidate retained subset, never the whole body.

    Exclusions come from the trusted adapter's explicit edit records. New local
    references must be disjoint from the remaining retained keys. The caller
    must independently validate edited/reference fields and the complete body.
    """
    if (type(authorization) is not FormRetentionAuthorization
            or authorization.task_context != task_context
            or authorization.task_receipt_id != task_receipt.receipt_id
            or authorization.authenticated_response_sha256 != authenticated_response_sha256
            or authorization.target != target):
        raise ValueError('form_retention_scope_mismatch')
    verify_source_authorization(receipt=task_receipt, context=task_context,
        policy=task_policy, secret=secret, now_epoch=now_epoch)
    context = _context(task_context, task_receipt.receipt_id, authenticated_response_sha256,
        target, authorization.fields)
    verify_source_authorization(receipt=authorization.receipt, context=context,
        policy=retention_policy, secret=secret, now_epoch=now_epoch)
    if authorization.receipt.expires_at_epoch > task_receipt.expires_at_epoch:
        raise ValueError('form_retention_exceeds_task_expiry')
    for keys in (excluded_keys, reference_keys):
        if type(keys) is not tuple or any(type(k) is not str or not k for k in keys) or len(set(keys)) != len(keys):
            raise ValueError('form_retention_keys_invalid')
    baseline_keys = {key for key, _ in authorization.fields}
    if not set(excluded_keys) <= baseline_keys:
        raise ValueError('form_retention_unknown_exclusion')
    retained = tuple(row for row in authorization.fields if row[0] not in excluded_keys)
    if set(reference_keys) & {key for key, _ in retained}:
        raise ValueError('form_retention_reference_overlap')
    if dict(_fields(current_fields)) != dict(retained):
        raise ValueError('form_retention_fields_changed')
    return retained

"""One explicit public edit of an authenticated form, without value references.

The trusted adapter supplies the signed original fields and exact submitter.
No field values are persisted; a receipt proves transport, not business success.
"""
import secrets
from urllib.parse import unquote_plus
from .adapters import DestinationReceipt
from .contracts import canonical_sha256
from .form_retention import FormRetentionAuthorization, validate_form_retention
from .native_transactions import _request_pairs
from .egress_guard import validate_egress
from .transaction_ledger import LedgerError, TransactionState


class RetainedFormTransaction:
    def __init__(self, *, authorization, task_receipt, task_policy, retention_policy, secret,
                 ledger, editable_public_parameters, protected_values, submitter_id,
                 submitter_backend_id, submitter_locator, encoding, now_epoch):
        if (type(authorization) is not FormRetentionAuthorization
                or encoding not in ('application/x-www-form-urlencoded','multipart/form-data')
                or type(submitter_id) is not str or type(submitter_backend_id) is not str
                or not submitter_backend_id.isdecimal() or type(submitter_locator) is not str or not submitter_locator
                or type(editable_public_parameters) is not tuple or not editable_public_parameters
                or any(type(k) is not str or not k for k in editable_public_parameters)
                or len(set(editable_public_parameters))!=len(editable_public_parameters)
                or not set(editable_public_parameters)<=dict(authorization.fields).keys()
                or type(protected_values) is not tuple
                or any(type(v) is not str or not v for v in protected_values)):
            raise ValueError('retained_form_configuration_invalid')
        self.authorization=authorization;self.target=authorization.target;self.ledger=ledger
        self._validation=dict(task_context=authorization.task_context,task_receipt=task_receipt,
            task_policy=task_policy,retention_policy=retention_policy,secret=secret,
            authenticated_response_sha256=authorization.authenticated_response_sha256)
        self._editable=frozenset(editable_public_parameters);self._protected=protected_values
        self._submitter=(submitter_id,submitter_backend_id,submitter_locator);self._encoding=encoding
        self._edits={};self._permit=None;self._ticket=None;self._started=False
        # Stable across receipt renewal and DOM reload. Live document/backend
        # identity is revalidated separately; neither may reset consumption.
        self.transaction_id=canonical_sha256(dict(kind='retained-form-edit-v1',
            context=authorization.task_context.context_sha256,url=self.target.url,method=self.target.method,
            submitter_locator=submitter_locator))
        self._validate(authorization.fields,(),now_epoch)

    def _validate(self,fields,excluded,now):
        return validate_form_retention(self.authorization,**self._validation,target=self.target,
            current_fields=fields,excluded_keys=excluded,now_epoch=now)

    def _identity(self,document_id,current_session_id,form_backend_id):
        if (document_id,current_session_id,form_backend_id)!=(self.target.document_id,
                self.authorization.task_context.session_id,self.target.form_backend_id):
            raise ValueError('retained_form_identity_mismatch')

    def protect(self,values):
        if type(values) not in (tuple,list) or any(type(v) is not str or not v for v in values):
            raise ValueError('retained_form_protected_invalid')
        self._protected=tuple(dict.fromkeys((*self._protected,*values)))

    def record_public_edit(self,parameter,value,*,now_epoch):
        # Adapter calls only after explicit native edit and exact readback.
        if self._started or parameter not in self._editable or type(value) is not str or '<AOC_REF_' in value:
            raise ValueError('retained_form_edit_not_authorized')
        self._validate(self.authorization.fields,(),now_epoch)
        validate_egress({parameter:value},self._protected)
        self._edits[parameter]=value

    def begin_submit(self,*,submitter_id,submitter_backend_id,submitter_locator,document_id,
                     current_session_id,form_backend_id,action_fresh,now_epoch):
        self._identity(document_id,current_session_id,form_backend_id)
        if (self._started or not self._edits or action_fresh is not True
                or (submitter_id,submitter_backend_id,submitter_locator)!=self._submitter):
            raise ValueError('retained_form_submit_not_eligible')
        self._validate(self.authorization.fields,(),now_epoch)
        validate_egress(self._edits,self._protected)
        context=self.authorization.task_context
        self.ledger.issue(binding_id=self.transaction_id,context_sha256=context.context_sha256,
            source_receipt_id=self.authorization.receipt.receipt_id,
            projection_id=canonical_sha256(dict(kind='authenticated-retention-projection',
                receipt=self.authorization.receipt.receipt_id)),registry_entry_id=context.destination_entry_id,
            now_epoch=now_epoch,budget_before=0,budget_delta=0,protected_values=self._protected)
        self._started=True
        self.ledger.reserve(self.transaction_id,now_epoch=now_epoch)
        self._permit=(secrets.token_hex(24),now_epoch)
        return self._permit[0]

    def dispatch(self,*,permit,url,method,content_type,body,document_id,current_session_id,
                 form_backend_id,now_epoch,continue_request):
        completed=False
        try:
            if (self._permit is None or permit!=self._permit[0] or self._ticket is not None
                    or not 0<=now_epoch-self._permit[1]<=5):
                raise ValueError('retained_form_permit_invalid')
            self._permit=None
            self._identity(document_id,current_session_id,form_backend_id)
            if (url,method)!=(self.target.url,self.target.method):
                raise ValueError('retained_form_destination_mismatch')
            validate_egress(unquote_plus(url),self._protected)
            validate_egress(self._edits,self._protected)
            pairs=_request_pairs(content_type,body,self._encoding);params=dict(pairs)
            if len(params)!=len(pairs):raise ValueError('retained_form_duplicate_parameter')
            baseline=dict(self.authorization.fields)
            retained=tuple((k,params[k]) for k in baseline if k not in self._edits and k in params)
            self._validate(retained,tuple(self._edits),now_epoch)
            if params!={**baseline,**self._edits}:raise ValueError('retained_form_parameters_mismatch')
            if self.ledger.read_record(self.transaction_id).state is not TransactionState.RESERVED:
                raise ValueError('retained_form_not_reserved')
            self.ledger.record_submit_intent(self.transaction_id,now_epoch=now_epoch)
            continue_request()
            if self.ledger.read_record(self.transaction_id).state is not TransactionState.SUBMIT_INTENT:
                raise ValueError('retained_form_dispatch_state_changed')
            self._ticket=secrets.token_hex(24);completed=True
            return self._ticket
        finally:
            if not completed:self.abort_pending(now_epoch=now_epoch)

    def record_receipt(self,*,ticket,receipt,now_epoch):
        completed=False
        try:
            if (self._ticket is None or ticket!=self._ticket or type(receipt) is not DestinationReceipt
                    or receipt.success_condition_id!='form.retention.submit' or receipt.succeeded is not True):
                raise ValueError('retained_form_receipt_invalid')
            self.ledger.consume(self.transaction_id,destination_receipt_sha256=receipt.receipt_sha256,now_epoch=now_epoch)
            self._ticket=None;completed=True
        finally:
            if not completed:self.abort_pending(now_epoch=now_epoch)

    def abort_pending(self,*,now_epoch):
        try:record=self.ledger.read_record(self.transaction_id)
        except LedgerError as error:
            if error.code!='binding_not_found':raise
        else:
            if record.state in (TransactionState.RESERVED,TransactionState.SUBMIT_INTENT):
                self.ledger.mark_in_doubt(self.transaction_id,stage='external_side_effect',reason_code='submit_failed',now_epoch=now_epoch)
        self._permit=self._ticket=None

    def cancel_submit(self,*,now_epoch):
        if self._permit is not None:self.abort_pending(now_epoch=now_epoch)

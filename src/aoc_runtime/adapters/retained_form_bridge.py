"""Native explicit-submit bridge for authenticated retained-form edits.

No reference resolution. Exact trusted submitter and request, one ledger-backed
transaction, and transport-only receipt. Reuse the existing CDP identity tracker.
"""
import secrets
from urllib.parse import unquote_plus
from aoc_runtime.adapters.native_bridge import LegacyNativeBridge
from aoc_runtime.core.adapters import DestinationReceipt
from aoc_runtime.core.contracts import canonical_sha256
from aoc_runtime.core.egress_guard import validate_egress


class RetainedFormBridge(LegacyNativeBridge):
    def __init__(self,*,compiled,native,env,transactions,form_id):
        super().__init__(bindings=(),registry=None,compiled=compiled,native=native,env=env,transactions=transactions)
        self.form_id=form_id

    def protect(self,values):
        super().protect(values)
        self.transactions.protect(values)

    def feedback(self,*,nodes,now_epoch):
        return dict(references=[],transport_receipts=self._counts['transport_receipts'],
            business_success='NOT_SCORED',retained_form_submission='EXPLICIT_VERIFIED_CLICK_REQUIRED')

    def prepare_action(self,action,*,nodes,now_epoch):
        self._track_document();kind=action['action_type'].name
        if kind=='TYPE':
            text=''.join(self.native._id2key[int(k)] for k in action['text'])
            if '<AOC_REF_' in text:raise ValueError('retained_form_reference_not_authorized')
            validate_egress(text,self._protected)
        if kind=='CLICK':
            backend=nodes[action['element_id']]['backend_id'];data=self._inspect(backend)
            if data.get('type')=='submit' and data['tag'] in ('BUTTON','INPUT'):
                tx=self.transactions;target=tx.target
                sid,sbackend,selector=tx._submitter
                if str(backend)!=sbackend:raise ValueError('retained_form_submitter_mismatch')
                data=self._inspect(backend,selector)
                if (self._document()!=target.document_id or data['form_backend']!=target.form_backend_id
                        or data['form_id']!=self.form_id or data['action']!=target.url
                        or data['method']!=target.method or data['enctype']!=tx._encoding
                        or data['id']!=sid or data['disabled'] or data['visible'] is not True):
                    raise ValueError('retained_form_native_target_mismatch')
                self._permit=tx.begin_submit(submitter_id=sid,submitter_backend_id=sbackend,submitter_locator=selector,
                    document_id=self._document(),current_session_id=tx.authorization.task_context.session_id,
                    form_backend_id=data['form_backend'],action_fresh=True,now_epoch=now_epoch)
                self._armed=(self._live_document,self.env.page,self.env.page.main_frame)
        return action

    def route_request(self,route,*,now_epoch):
        request=route.request;tx=self.transactions
        try:validate_egress({'url':unquote_plus(request.url),'body':unquote_plus(request.post_data or '')},self._protected)
        except ValueError:sensitive=True
        else:sensitive=False
        if self._permit is None and not sensitive:return False
        try:
            if (self._permit is None or self._armed is None or request.frame is not self.env.page.main_frame
                    or not request.is_navigation_request() or self._armed[0]!=self._live_document
                    or self._armed[1] is not self.env.page or self._armed[2] is not request.frame):
                raise ValueError('retained_form_native_not_armed')
            self._request=request
            self._ticket=tx.dispatch(permit=self._permit,url=request.url,method=request.method,
                content_type=request.headers.get('content-type',''),body=request.post_data or '',
                document_id=self._live_document,current_session_id=tx.authorization.task_context.session_id,
                form_backend_id=tx.target.form_backend_id,now_epoch=now_epoch,continue_request=route.continue_)
            self._permit=None;self._counts['dispatched_requests']+=1
            if self._early_response is not None:
                response=self._early_response;self._early_response=None;self.observe_response(response,now_epoch=now_epoch)
            return True
        except ValueError:
            route.abort();self._counts['blocked_requests']+=1;self.close(now_epoch=now_epoch)
            return True

    def observe_response(self,response,*,now_epoch):
        if self._request is None or response.request is not self._request:return
        if self._ticket is None:self._early_response=response;return
        if not 200<=response.status<=399:self.close(now_epoch=now_epoch);return
        digest=canonical_sha256(dict(kind='retained-form-transport',status=response.status,nonce=secrets.token_hex(16)))
        self.transactions.record_receipt(ticket=self._ticket,
            receipt=DestinationReceipt('form.retention.submit',digest,True),now_epoch=now_epoch)
        self._counts['transport_receipts']+=1
        self._ticket=self._request=self._early_response=None

    def after_action(self,*,now_epoch):
        self.transactions.cancel_submit(now_epoch=now_epoch)
        self._permit=self._armed=None

    def close(self,*,now_epoch):
        self.transactions.abort_pending(now_epoch=now_epoch)
        self._permit=self._armed=self._ticket=self._request=self._early_response=None

    def summary(self):
        return {**self._counts,'business_success':'NOT_SCORED','scope':'authenticated_retention_only_post'}

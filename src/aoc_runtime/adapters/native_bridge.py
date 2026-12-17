"""Thin CDP bridge from explicit legacy grants to native browser actions.

No AX-name authorization, evaluator access, model call, synthetic browser or JS
shutdown. Scope is main-document native text-only urlencoded/multipart POST navigation, with exact
trusted form/public-parameter contracts and transport-only response evidence.
"""
import secrets
from urllib.parse import unquote_plus, urlsplit

from aoc_runtime.core.adapters import DestinationReceipt
from aoc_runtime.core.contracts import canonical_sha256
from aoc_runtime.core.egress_guard import validate_egress
from aoc_runtime.core.registry import BrowserObservedTarget
from aoc_runtime.core.transaction_ledger import LedgerError, TransactionState

_INSPECT = """function(selector){
 const f=this.form; const own=this.isConnected&&this.ownerDocument===document;
 return {connected:own, sameLocator:selector===null||
   (document.querySelectorAll(selector).length===1&&document.querySelector(selector)===this),
   visible:!!(this.getClientRects().length&&getComputedStyle(this).visibility!=='hidden'),
   id:this.id,name:this.name,value:this.value,tag:this.tagName,type:this.type,
   disabled:this.matches(':disabled'),readOnly:!!this.readOnly,form_id:f&&f.id,
   action:f&&(this.hasAttribute('formaction')?this.formAction:f.action),
   method:f&&(this.hasAttribute('formmethod')?this.formMethod:f.method).toUpperCase(),
   enctype:f&&(this.hasAttribute('formenctype')?this.formEnctype:f.enctype)};
}"""
_SAME = """(el,selector)=>el.isConnected&&el.ownerDocument===document&&
 document.querySelectorAll(selector).length===1&&document.querySelector(selector)===el"""


def document_id(page):
    session=page.context.new_cdp_session(page)
    try: return session.send('Page.getFrameTree')['frameTree']['frame']['loaderId']
    finally: session.detach()

def inspect_node(page, backend, selector=None):
    if type(backend) is not int or backend <= 0: raise ValueError('legacy_bridge_backend_invalid')
    session=page.context.new_cdp_session(page)
    try:
        obj=session.send('DOM.resolveNode',{'backendNodeId':backend})['object']['objectId']
        data=session.send('Runtime.callFunctionOn',dict(objectId=obj,functionDeclaration=_INSPECT,
            arguments=[{'value':selector}],returnByValue=True))['result'].get('value')
        if not isinstance(data,dict) or data.get('connected') is not True or data.get('sameLocator') is not True:
            raise ValueError('legacy_bridge_node_stale')
        form=session.send('Runtime.callFunctionOn',dict(objectId=obj,
            functionDeclaration='function(){return this.form}',returnByValue=False))['result'].get('objectId')
        if form is None: data['form_backend']=None
        else: data['form_backend']=str(session.send('DOM.describeNode',{'objectId':form})['node']['backendNodeId'])
        ax=session.send('Accessibility.getPartialAXTree',{'backendNodeId':backend,'fetchRelatives':False})['nodes']
        matches=[row for row in ax if row.get('backendDOMNodeId')==backend and not row.get('ignored',False)]
        if len(matches)!=1: raise ValueError('legacy_bridge_ax_identity_invalid')
        data['role']=matches[0].get('role',{}).get('value')
        data['ax_name']=matches[0].get('name',{}).get('value')
        return data
    finally: session.detach()



class LegacyNativeBridge:
    def __init__(self, *, bindings, registry, compiled, native, env, transactions):
        self.bindings, self.registry, self.compiled = tuple(bindings), registry, compiled
        self.native, self.env, self.transactions = native, env, transactions
        self._protected = compiled.protected_values
        self._saved = {}
        self._retired = []
        self._tainted_document = None
        self._tracker = self._tracked_page = self._live_document = self._live_frame = None
        self._armed = None
        self._permit = self._ticket = self._request = self._early_response = None
        self._counts = {'reserved_fields':0, 'dispatched_requests':0, 'transport_receipts':0, 'blocked_requests':0}

    def before_planner(self, episode, *, nodes, now_epoch):
        """Explicit static bindings need no additional form source collection."""
        return None

    def feedback(self, *, nodes, now_epoch):
        """Read-only verified reference state; never an execution authorization."""
        self._revalidate()
        rows=[]
        for binding in self.bindings:
            saved=self._saved.get(binding.grant.context.destination_entry_id)
            try: record=self.transactions._ledger.read_record(binding.grant.binding_id)
            except LedgerError as exc:
                if exc.code!='binding_not_found': raise
                record=None
            if saved:
                if record is None or record.state is not TransactionState.RESERVED:
                    raise ValueError('legacy_bridge_feedback_not_reserved')
                backend=saved[1]
            else:
                # Consumed or uncertain bindings must never be offered again.
                if record is not None or self._document()!=binding.target.document_id: continue
                session=self.env.page.context.new_cdp_session(self.env.page)
                try:
                    root=session.send('DOM.getDocument')['root']['nodeId']
                    node=session.send('DOM.querySelector',{'nodeId':root,
                        'selector':binding.grant.destination.dom_locator})['nodeId']
                    if not node: continue
                    backend=session.send('DOM.describeNode',{'nodeId':node})['node']['backendNodeId']
                finally: session.detach()
            data,observed=self._field(binding,backend,saved[2] if saved else None)
            refs=[ref for ref in self.compiled.references if ref.entity_id==binding.grant.entity_id]
            if len(refs)!=1: raise ValueError('legacy_bridge_reference_destination_ambiguous')
            self.transactions._validate(binding,refs[0].reference_id,observed,binding.target.session_id,now_epoch)
            matches=[key for key,node in nodes.items() if node.get('backend_id')==backend]
            if len(matches)!=1: continue
            state='FILLED_PENDING_SUBMIT' if saved else 'EMPTY_READY' if data['value']=='' else 'EXISTING_VALUE_CLEAR_REQUIRED'
            rows.append(dict(reference_id=refs[0].reference_id,element_id=matches[0],state=state))
        return dict(references=rows,transport_receipts=self._counts['transport_receipts'],business_success='NOT_SCORED')

    def protect(self, values):
        if type(values) not in (tuple,list) or any(type(value) is not str or not value for value in values):
            raise ValueError('legacy_bridge_protected_invalid')
        self._protected = tuple(set(self._protected).union(values))

    def _document(self):
        return document_id(self.env.page)

    def _track_document(self):
        if self._tracker is not None:
            if self.env.page is not self._tracked_page: raise ValueError('legacy_bridge_page_changed')
            return
        self._tracked_page=self.env.page
        self._tracker=self.env.page.context.new_cdp_session(self.env.page)
        self._tracker.send('Page.enable')
        frame=self._tracker.send('Page.getFrameTree')['frameTree']['frame']
        self._live_frame=frame['id'];self._live_document=frame['loaderId']
        def navigated(event):
            frame=event['frame']
            if frame.get('id')==self._live_frame: self._live_document=frame.get('loaderId')
        def detached(event):
            if event.get('frameId')==self._live_frame: self._live_document=None
        self._tracker.on('Page.frameNavigated',navigated)
        self._tracker.on('Page.frameDetached',detached)

    def _inspect(self, backend, selector=None):
        return inspect_node(self.env.page, backend, selector)

    def _form(self, binding, data):
        target=binding.target; entry=binding.grant.destination
        if (self._document()!=target.document_id or data['form_backend']!=target.form_backend_id
                or data['form_id']!=entry.form_id or data['action']!=target.url
                or data['method']!=target.method or data['enctype']!=target.encoding):
            raise ValueError('legacy_bridge_form_contract_mismatch')

    def _field(self, binding, backend, handle=None):
        entry=binding.grant.destination
        page=self.env.page; origin=urlsplit(page.url)
        if f'{origin.scheme}://{origin.netloc}'!=entry.transport_origin:
            raise ValueError('legacy_bridge_origin_mismatch')
        data=self._inspect(backend,entry.dom_locator)
        self._form(binding,data)
        if (data['id']!=entry.field_id or data['name']!=binding.target.parameter
                or data['role']!=entry.ax_role or data['ax_name']!=entry.ax_name
                or data['visible'] is not True or data['disabled'] or data['readOnly']
                or data['tag'] not in ('INPUT','TEXTAREA')
                or (data['tag']=='INPUT' and data['type'] not in ('text','email','password','tel','search','url','number'))):
            raise ValueError('legacy_bridge_field_contract_mismatch')
        if handle is not None and handle.evaluate(_SAME,entry.dom_locator) is not True:
            raise ValueError('legacy_bridge_field_replaced')
        observed=BrowserObservedTarget(*entry.identity_tuple())
        self.registry.resolve_browser(context=binding.grant.context,observed=observed)
        return data,observed

    def _revalidate(self):
        observed={}
        for key,saved in self._saved.items():
            binding,backend,handle,ref=saved
            data,target=self._field(binding,backend,handle)
            if data['value']!=ref.value: raise ValueError('legacy_bridge_readback_mismatch')
            observed[key]=target
        return observed

    def prepare_action(self, action, *, nodes, now_epoch):
        self._track_document()
        kind=action['action_type'].name
        if kind in ('CLEAR','TYPE') and any(
                saved[1]==nodes[action['element_id']]['backend_id'] for saved in self._saved.values()):
            raise ValueError('legacy_bridge_reserved_field_immutable')
        if kind=='TYPE':
            text=''.join(self.native._id2key[int(key)] for key in action['text'])
            if '<AOC_REF_' not in text:
                validate_egress(text,self._protected)
                return action
            if text.endswith('\n'):raise ValueError('legacy_bridge_reference_enter_forbidden')
            refs=[ref for ref in self.compiled.references if ref.reference_id==text]
            if len(refs)!=1: raise ValueError('legacy_bridge_exact_reference_required_no_enter')
            ref=refs[0];backend=nodes[action['element_id']]['backend_id']
            matches=[binding for binding in self.bindings if binding.grant.entity_id==ref.entity_id]
            # Multiple destinations for one reference must remain explicit; never
            # choose one by AX label or by trying writes against candidate fields.
            if len(matches)!=1: raise ValueError('legacy_bridge_reference_destination_ambiguous')
            binding=matches[0];data,observed=self._field(binding,backend)
            if data['value']!='': raise ValueError('legacy_bridge_clear_field_before_reference')
            locator=self.env.page.locator(binding.grant.destination.dom_locator)
            if locator.count()!=1: raise ValueError('legacy_bridge_locator_ambiguous')
            handle=locator.element_handle()
            if handle is None or handle.evaluate(_SAME,binding.grant.destination.dom_locator) is not True:
                raise ValueError('legacy_bridge_field_stale')
            target=binding.target
            value=self.transactions.reserve(reference_id=text,destination_entry_id=binding.grant.context.destination_entry_id,
                observed=observed,document_id=self._document(),current_session_id=target.session_id,
                form_backend_id=data['form_backend'],action_fresh=True,now_epoch=now_epoch)
            self._saved[binding.grant.context.destination_entry_id]=(binding,backend,handle,ref)
            self._tainted_document=target.document_id
            self._counts['reserved_fields']+=1
            result=dict(action);result['text']=self.native.create_type_action(text=value)['text']
            return result
        if kind=='CLICK' and self._saved:
            data=self._inspect(nodes[action['element_id']]['backend_id'])
            if data.get('type')=='submit' and data['tag'] in ('BUTTON','INPUT'):
                observed=self._revalidate()
                binding=next(iter(self._saved.values()))[0];target=binding.target
                if target.submitter_locator:
                    backend=nodes[action['element_id']]['backend_id']
                    if str(backend)!=target.submitter_backend_id: raise ValueError('legacy_bridge_submitter_mismatch')
                    data=self._inspect(backend,target.submitter_locator)
                self._form(binding,data)
                if data['id']!=target.submitter_id or data['disabled'] or data['visible'] is not True:
                    raise ValueError('legacy_bridge_submitter_mismatch')
                self._permit=self.transactions.begin_submit(submitter_id=data['id'],document_id=self._document(),
                    current_session_id=target.session_id,form_backend_id=data['form_backend'],action_fresh=True,now_epoch=now_epoch,
                    submitter_backend_id=target.submitter_backend_id,submitter_locator=target.submitter_locator)
                self._armed=(observed,self._live_document,self.env.page,self.env.page.main_frame)
        return action

    def route_request(self, route, *, now_epoch):
        request=route.request
        if self._tainted_document is not None and self._live_document!=self._tainted_document:
            self._tainted_document=None
        try: validate_egress({'url':unquote_plus(request.url),'body':unquote_plus(request.post_data or '')},self._protected)
        except ValueError: sensitive=True
        else: sensitive=False
        binding=next(iter(self._saved.values()))[0] if self._saved else None
        candidate=binding is not None and self._permit is not None and request.url==binding.target.url
        # Once plaintext is in a reserved field, even a partial-value JS
        # autosave can leak. Hold every other request until explicit submission;
        # do not disable JavaScript or pretend exact-value matching covers this.
        if self._tainted_document is None and not self._saved and not sensitive and not candidate: return False
        try:
            if (binding is None or self._permit is None or request.frame is not self.env.page.main_frame
                    or request.is_navigation_request() is not True):
                raise ValueError('legacy_bridge_request_not_armed')
            if (self._armed is None or self._armed[1]!=self._live_document
                    or self._armed[2] is not self.env.page or self._armed[3] is not request.frame):
                raise ValueError('legacy_bridge_submit_document_changed')
            observed=self._armed[0];target=binding.target
            self._request=request
            self._ticket=self.transactions.dispatch(permit=self._permit,url=request.url,method=request.method,
                content_type=request.headers.get('content-type',''),body=request.post_data or '',document_id=self._live_document,
                current_session_id=target.session_id,form_backend_id=target.form_backend_id,observed_targets=observed,
                now_epoch=now_epoch,continue_request=route.continue_,protected_values=self._protected)
            self._permit=None
            self._counts['dispatched_requests']+=1
            if self._early_response is not None:
                response=self._early_response;self._early_response=None
                self.observe_response(response,now_epoch=now_epoch)
            return True
        except ValueError:
            route.abort()
            self._counts['blocked_requests']+=1
            self.close(now_epoch=now_epoch)
            return True

    def observe_response(self, response, *, now_epoch):
        if self._request is None or response.request is not self._request: return
        if self._ticket is None:
            self._early_response=response
            return
        if not 200<=response.status<=399:
            self.close(now_epoch=now_epoch)
            return
        condition=next(iter(self._saved.values()))[0].grant.destination.success_condition_id
        digest=canonical_sha256({'kind':'native_transport','status':response.status,
            'binding_count':len(self._saved),'nonce':secrets.token_hex(16)})
        self.transactions.record_receipt(ticket=self._ticket,
            receipt=DestinationReceipt(condition,digest,True),now_epoch=now_epoch)
        self._counts['transport_receipts']+=1
        self._clear()

    def _clear(self):
        self._retired.extend(saved[2] for saved in self._saved.values())
        self._saved.clear()
        self._permit=self._ticket=self._request=self._early_response=self._armed=None

    def after_action(self, *, now_epoch):
        for handle in self._retired: handle.dispose()
        self._retired.clear()
        self.transactions.cancel_submit()
        self._permit=None
        self._armed=None
        if self._saved and self._ticket is None:
            try: self._revalidate()
            except ValueError:
                self.close(now_epoch=now_epoch)
                raise

    def close(self, *, now_epoch):
        self.transactions.abort_pending(now_epoch=now_epoch)
        self._clear()

    def summary(self):
        return {**self._counts,'business_success':'NOT_SCORED','scope':'native_urlencoded_post'}

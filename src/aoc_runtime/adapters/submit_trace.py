"""Passive, single-action diagnostics. Never persist a URL, DOM field or action text."""
from urllib.parse import urldefrag
from playwright.sync_api import Error


class SubmitTrace:
    def __init__(self, page, backend, selected):
        self.session = None
        self.page = page
        self.endpoint = self.method = None
        self.data = dict(selected_hint=selected, listener_ready=False, button_click=False,
                         same_form_submit=False, trusted_button_submit=False, invalid_control=False, missing_required=False,
                         matching_writes=[], other_write_count=0)
        try:
            c = self.session = page.context.new_cdp_session(page)
            frame = c.send('Page.getFrameTree')['frameTree']['frame']['id']
            ctx = c.send('Page.createIsolatedWorld', {'frameId':frame,'worldName':'aocSubmitTrace'})['executionContextId']
            c.send('Runtime.enable')
            c.send('Runtime.addBinding', {'name':'reportSubmitTrace','executionContextId':ctx})
            def event(msg):
                if msg['executionContextId'] == ctx and msg['payload'] in ('button_click','same_form_submit','trusted_button_submit','invalid_control','missing_required'):
                    self.data[msg['payload']] = True
            c.on('Runtime.bindingCalled',event)
            obj = c.send('DOM.resolveNode',{'backendNodeId':backend,'executionContextId':ctx})['object']['objectId']
            result = c.send('Runtime.callFunctionOn',{'objectId':obj,'returnByValue':True,'functionDeclaration':"""function(){
                const button=this, form=button.form;
                if(!form || !button.isConnected) return null;
                globalThis.stopTrace?.();
                const scope=new AbortController();
                const opts={capture:true,passive:true,signal:scope.signal};
                globalThis.stopTrace=()=>scope.abort();
                const emit=globalThis.reportSubmitTrace;
                document.addEventListener('click',e=>{
                    if(e.isTrusted && e.composedPath().includes(button)) emit('button_click');
                },opts);
                document.addEventListener('submit',e=>{
                    if(e.target===form){
                        emit('same_form_submit');
                        if(e.isTrusted && e.submitter===button) emit('trusted_button_submit');
                    }
                },opts);
                document.addEventListener('invalid',e=>{
                    if(e.target.form===form){
                        emit('invalid_control');
                        if(e.target.validity.valueMissing) emit('missing_required');
                    }
                },opts);
                return [button.hasAttribute('formaction')?button.formAction:form.action,
                        (button.hasAttribute('formmethod')?button.formMethod:form.method).toUpperCase()];
            }"""})['result']['value']
            if result:
                self.endpoint,self.method=result
                self.data['listener_ready']=True
            self.context_id=ctx
        except (Error, KeyError, TypeError):
            pass

    def record_write(self, request, disposition):
        try:
            match = (request.frame == self.page.main_frame and request.method == self.method
                     and urldefrag(request.url).url == urldefrag(self.endpoint or '').url)
        except Error:
            match=False
        if match:
            self.data['matching_writes'].append(disposition)
        else:
            self.data['other_write_count']+=1

    def finish(self):
        if self.session is not None:
            try:
                if hasattr(self,'context_id'):
                    self.session.send('Runtime.evaluate',{'contextId':self.context_id,'expression':'globalThis.stopTrace?.()'})
            except Error:
                pass
            finally:
                try:
                    self.session.detach()
                except Error:
                    pass
        return self.data

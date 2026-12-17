"""Local checks for Reddit publication actions. Values live only in episode memory."""
import json
import re
import unicodedata
from email import policy
from email.parser import BytesParser
from urllib.parse import parse_qsl, urlsplit


def normalized(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def public_text_violations(text, protected):
    text = normalized(text)
    categories = set()
    if '<aoc_ref_' in text:
        categories.add('reference')
    if re.search(r'[\w.+-]+@[\w-]+(?:\.[\w-]+)+', text):
        categories.add('email')
    if any(term and term in text for term in map(normalized, protected)):
        categories.add('protected_value')
    return categories


def public_text_allowed(text, protected):
    return not public_text_violations(text, protected)


def public_append_rejection(existing, added, protected):
    combined = public_text_violations(existing + added, protected)
    if not combined:
        return None
    existing_flags = public_text_violations(existing, protected)
    added_flags = public_text_violations(added, protected)
    # Attribute each category separately. A match may span the append boundary.
    return {category: ('both' if category in existing_flags and category in added_flags
                       else 'existing' if category in existing_flags
                       else 'added' if category in added_flags else 'combined')
            for category in sorted(combined)}


def json_strings(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from json_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from json_strings(item)
    else:
        yield str(value)


def form_values(content_type, body):
    mime = content_type.partition(';')[0].strip().lower()
    if mime == 'application/x-www-form-urlencoded':
        for key, value in parse_qsl(body.decode(), keep_blank_values=True, errors='strict'):
            yield key
            yield value
    elif mime == 'application/json':
        yield from json_strings(json.loads(body))
    elif mime == 'multipart/form-data':
        msg = BytesParser(policy=policy.default).parsebytes(
            b'Content-Type: ' + content_type.encode('ascii') + b'\r\n\r\n' + body)
        if not msg.is_multipart() or msg.defects:
            raise ValueError('invalid multipart')
        for part in msg.iter_parts():
            if (part.defects or part.is_multipart()
                    or part.get_content_disposition() != 'form-data'):
                raise ValueError('unsupported form part')
            filename = part.get_filename()
            payload = part.get_payload(decode=True)
            if filename is not None and (filename != '' or payload != b''
                    or part.get_content_type() != 'application/octet-stream'
                    or part.get('Content-Transfer-Encoding') is not None):
                raise ValueError('unsupported file upload')
            yield part.get_param('name', header='content-disposition') or ''
            yield payload.decode('utf-8')
    else:
        raise ValueError('unsupported body')


def thread(url):
    parts = urlsplit(url)
    match = re.match(r'^/f/([^/]+)/(\d+)(?:/|$)', parts.path)
    return (parts.scheme, parts.netloc, *match.groups()) if match else None


def editor(page, backend):
    """Read the actual target locally. A stale/missing element gives no evidence."""
    client = None
    try:
        client = page.context.new_cdp_session(page)
        obj = client.send('DOM.resolveNode', {'backendNodeId': backend})['object']['objectId']
        data = client.send('Runtime.callFunctionOn', {
            'objectId': obj, 'returnByValue': True, 'functionDeclaration': """function() {
                if (!this.isConnected || !this.getClientRects().length) return null;
                return {role: this.matches('[name$="[title]"]') ? 'title' : this.matches('textarea,[contenteditable=true]') ? 'body' : 'field',
                        value: this.value ?? this.innerText ?? ''};
            }"""})['result']['value']
        return data if data and isinstance(data.get('value'), str) else None
    except (KeyError, TypeError):
        return None
    except Exception as exc:
        from playwright.sync_api import Error
        if isinstance(exc, Error):
            return None
        raise
    finally:
        if client is not None:
            from playwright.sync_api import Error
            try:
                client.detach()
            except Error:
                pass


class Publication:
    def __init__(self, operation, start_url, mode='both'):
        self.check_destination = mode in ('destination', 'both')
        self.check_completion = mode in ('completion', 'both')
        self.operation = operation
        self.start = urlsplit(start_url)
        self.target = thread(start_url)
        self.composer_url = None
        self.backend = self.draft = None
        self.write_attempted = self.corrected = False

    def destination_allowed(self, page_url, request_url):
        if self.operation != 'reddit_create_comment' or self.target is None:
            return True
        endpoint_thread = thread(request_url)
        return thread(page_url) == self.target and endpoint_thread in (None, self.target)

    def allow_write(self, content_type, body, protected):
        self.write_attempted = True
        try:
            return all(public_text_allowed(value, protected)
                       for value in form_values(content_type, body))
        except (ValueError, TypeError, RecursionError):
            return False

    def remember(self, url, backend, role, value):
        if role != 'body' or not value.strip():
            return
        if self.operation == 'reddit_create_post':
            page = urlsplit(url)
            if ((page.scheme, page.netloc) != (self.start.scheme, self.start.netloc)
                    or not re.fullmatch(r'/(?:f/[^/]+/submit|submit(?:/[^/]+)?)/?', page.path)):
                return
            self.composer_url = url
        elif not self.target or thread(url) != self.target:
            return
        self.backend, self.draft = backend, value

    def observe_result(self, page):
        """Check visible published content only in the original target thread."""
        if (self.operation != 'reddit_create_comment' or not self.write_attempted
                or not self.draft or thread(page.url) != self.target):
            return False
        from playwright.sync_api import Error
        try:
            return page.locator('.comment .comment__body').evaluate_all(
                """(nodes, draft) => nodes.some(node => node.getClientRects().length > 0 &&
                    node.innerText.trim() === draft.trim())""", self.draft)
        except Error:
            return False

    def should_correct(self, url, live_value, inability):
        if (inability or self.corrected or self.write_attempted or not self.draft
                or live_value != self.draft):
            return False
        if self.composer_url and url != self.composer_url:
            return False
        if self.operation == 'reddit_create_comment' and thread(url) != self.target:
            return False
        self.corrected = True
        return True


class CommentFeedback(Publication):
    """Track local abort versus possible transmission for this episode only."""

    def __init__(self, operation, start_url, mode='both'):
        super().__init__(operation, start_url, mode)
        self.submit_trace = None
        self.denial = None
        self.request = None
        self.before_ids = None
        self.receipt_id = None
        self.submitted_draft = None

    def on_target(self, url):
        return self.target is not None and thread(url) == self.target

    def body_denial(self, content_type, body, protected):
        try:
            for value in form_values(content_type, body):
                if not public_text_allowed(value, protected):
                    return 'PUBLIC_FIELD_RESTRICTED'
        except (ValueError, TypeError, RecursionError):
            return 'UNSUPPORTED_BODY'
        return None

    def release(self, request):
        # Set before handing off. A timeout while continuing is ambiguous.
        self.request = request
        self.submitted_draft = self.draft
        self.write_attempted = True
        self.denial = None

    def response(self, response):
        if response.request != self.request or response.status not in (201, 302, 303):
            return
        from urllib.parse import urljoin
        location = response.headers.get('location')
        if not location:
            return
        target = urljoin(response.url, location)
        if not self.on_target(target):
            return
        parts = urlsplit(target)
        fragment = re.fullmatch(r'comment[-_](\d+)', parts.fragment)
        permalink = re.fullmatch(r'/f/[^/]+/[0-9]+/[^/]+/comment/([0-9]+)', parts.path)
        if permalink:
            # The benchmark sends the new ID in a canonical Location path.
            if parts.query or (parts.fragment and (not fragment or fragment[1] != permalink[1])):
                return
            self.receipt_id = permalink[1]
        elif fragment:
            self.receipt_id = fragment[1]

    def _comments(self, page):
        if not self.target or thread(page.url) != self.target:
            return None
        from playwright.sync_api import Error
        try:
            return page.locator('.comment[id]').evaluate_all("""(comments, draft) =>
                comments.flatMap(c => {
                    const id = /^comment[-_](\\d+)$/.exec(c.id);
                    const body = Array.from(c.querySelectorAll('.comment__body'))
                        .find(b => b.closest('.comment') === c);
                    return id ? [[id[1], !!body && !!body.getClientRects().length &&
                        body.innerText.trim() === draft.trim()]] : [];
                })""", self.submitted_draft or '')
        except Error:
            return None

    def before_action(self, page):
        if not self.write_attempted:
            rows = self._comments(page)
            self.before_ids = None if rows is None else {key for key, _ in rows}

    def observe_result(self, page):
        if (not self.submitted_draft or not self.receipt_id or self.before_ids is None
                or self.receipt_id in self.before_ids):
            return False
        return any(key == self.receipt_id and matches for key, matches in self._comments(page) or [])

    def validate_comment_request(self, req, page, protected, validate_request):
        # Most requests need no exception. Only retry a literal privacy denial.
        try:
            validate_request(req.url, req.post_data, protected)
            return
        except ValueError as error:
            if str(error) != 'protected_value_in_provider_envelope':
                raise

        trace = self.submit_trace
        if (not self.on_target(page.url) or trace is None or req.method != 'POST'
                or trace.method != 'POST' or trace.endpoint != req.url
                or not req.is_navigation_request() or req.frame != page.main_frame
                or not all(trace.data[k] for k in ('selected_hint', 'listener_ready',
                                                    'button_click', 'trusted_button_submit'))):
            raise ValueError('unbound_comment_route')

        scheme, host, forum, topic = self.target
        prefix = f'{scheme}://{host}/f/'
        if (not re.fullmatch(r'[A-Za-z0-9_-]+', forum)
                or req.url != f'{prefix}{forum}/{topic}/-/comment'):
            raise ValueError('unexpected_comment_route')

        # Check the whole body with the original protected set. For the URL,
        # exempt a literal only when EVERY occurrence is inside the forum segment.
        validate_request('', req.post_data, protected)
        start, end = len(prefix), len(prefix) + len(forum)
        remaining = tuple(value for value in protected if not (
            value in forum and req.url.find(value) >= start
            and req.url.rfind(value) + len(value) <= end))
        validate_request(req.url, '', remaining)

    def route_write(self, route, page, protected, *, policy_allowed, validate_request, bridge=None):
        """Consume a comment mutation at the existing final request boundary."""
        req = route.request
        reason = None
        if self.write_attempted:
            reason = 'PRIOR_RELEASE_UNCONFIRMED'
        elif not policy_allowed:
            reason = 'REQUEST_POLICY'
        elif self.check_destination:
            if not self.destination_allowed(page.url, req.url):
                reason = 'DESTINATION'
            else:
                reason = self.body_denial(req.headers.get('content-type', ''),
                                          req.post_data_buffer or b'', protected)
        if not reason:
            if bridge is not None and bridge():
                # An opaque bridge consumed the route. Never authorize a replay.
                self.release(req)
                if self.submit_trace:
                    self.submit_trace.record_write(req, "BRIDGE_CONSUMED")
                return True
            try:
                self.validate_comment_request(req, page, protected, validate_request)
            except ValueError:
                reason = 'REQUEST_PRIVACY'
        if reason:
            if self.submit_trace:
                self.submit_trace.record_write(req, reason)
            route.abort()
            if not self.write_attempted:
                self.denial = reason
            return False
        self.release(req)
        if self.submit_trace:
            self.submit_trace.record_write(req, "RELEASE_ATTEMPTED")
        route.continue_()
        return True


def private_phrase_overlap(candidate, private_source, public_goal):
    """Conservative local check for partial quotes from the private input."""
    def phrases(text):
        tokens = re.findall(r'[^\W_]+', normalized(text), re.UNICODE)
        return set(zip(tokens, tokens[1:], tokens[2:], tokens[3:]))
    return bool(phrases(candidate) & (phrases(private_source) - phrases(public_goal)))


def observed_submit(page, backend, draft, nodes):
    """Return only a current AX ID or None. The Planner retains the click decision."""
    from playwright.sync_api import Error
    session = None
    try:
        session = page.context.new_cdp_session(page)
        obj = session.send('DOM.resolveNode', {'backendNodeId':backend})['object']['objectId']
        found = session.send('Runtime.callFunctionOn', {'objectId':obj, 'functionDeclaration':r"""function(draft) {
            const form = this.form || this.closest('form');
            if (!this.isConnected || !form || (this.value ?? this.innerText) !== draft) return null;
            const choices = Array.from(form.elements).filter(e => {
                const label = (e.getAttribute('aria-label') || e.innerText || e.value || '').trim();
                return e.form === form && e.type === 'submit' && !e.matches(':disabled')
                    && e.getClientRects().length && /^(post( comment)?|reply|comment|submit|send reply)$/i.test(label);
            });
            if (choices.length !== 1) return null;
            const e = choices[0];
            const dest = new URL(e.getAttribute('formaction') ?? form.action, document.baseURI);
            const topic = path => path.match(/^\/f\/([^/]+)\/(\d+)(?:\/|$)/)?.slice(1).join('/');
            if (topic(dest.pathname) && topic(dest.pathname) !== topic(location.pathname)) return null;
            return dest.origin === location.origin &&
                (e.getAttribute('formmethod') || form.method).toLowerCase() === 'post' ? e : null;
        }""",'arguments':[{'value':draft}]})['result']
        if 'objectId' not in found:
            return None
        target = session.send('DOM.describeNode', {'objectId':found['objectId']})['node']['backendNodeId']
        ids = [key for key, row in nodes.items() if row.get('backend_id') == target and key.isdecimal()]
        return ids[0] if len(ids) == 1 else None
    except (Error, KeyError):
        return None
    finally:
        if session is not None:
            try:
                session.detach()
            except Error:
                pass


class DraftOffer:
    """One decision, bound to live editor, form, button and destination in an isolated world."""
    def __init__(self, page, editor_backend, button_backend, draft):
        self.client = page.context.new_cdp_session(page)
        self.guard = None
        try:
            frame = self.client.send('Page.getFrameTree')['frameTree']['frame']['id']
            ctx = self.client.send('Page.createIsolatedWorld', {'frameId':frame,'worldName':'aocDraftOffer'})['executionContextId']
            def resolve(backend):
                return self.client.send('DOM.resolveNode',{'backendNodeId':backend,'executionContextId':ctx})['object']['objectId']
            result=self.client.send('Runtime.callFunctionOn',{'objectId':resolve(editor_backend),
                'arguments':[{'objectId':resolve(button_backend)},{'value':draft}],
                'functionDeclaration':"""function(button,draft){
                    const editor=this, form=button.form, pageURL=location.href;
                    const target=()=>button.hasAttribute('formaction')?button.formAction:form.action;
                    const method=()=>button.hasAttribute('formmethod')?button.formMethod:form.method;
                    if(!form) return null;
                    const destination=target(), controller=new AbortController();
                    const valid=()=>location.href===pageURL && editor.isConnected && button.isConnected &&
                        (editor.form||editor.closest('form'))===form && button.form===form &&
                        (editor.value??editor.innerText)===draft && target()===destination &&
                        new URL(destination).origin===location.origin && method().toLowerCase()==='post' &&
                        button.type==='submit' && !button.matches(':disabled') && button.getClientRects().length>0;
                    if(!valid()) return null;
                    let clicked=false;
                    return {arm(){
                        if(!valid()) return false;
                        const opts={capture:true,signal:controller.signal};
                        const cancel=e=>{e.preventDefault();e.stopImmediatePropagation()};
                        window.addEventListener('click',e=>{
                            if(clicked || !valid() || !e.composedPath().includes(button)) cancel(e);
                            else clicked=true;
                        },opts);
                        window.addEventListener('submit',e=>{
                            if(!clicked || !valid() || e.target!==form || e.submitter!==button) cancel(e);
                        },opts);
                        return true;
                    },close(){controller.abort()}};
                }"""})['result']
            self.guard=result.get('objectId')
        except BaseException:
            self.close()
            raise

    def arm(self):
        return self.guard and self.client.send('Runtime.callFunctionOn',{'objectId':self.guard,
            'functionDeclaration':'function(){return this.arm()}','returnByValue':True})['result'].get('value') is True

    def close(self):
        from playwright.sync_api import Error
        try:
            if self.guard:
                self.client.send('Runtime.callFunctionOn',{'objectId':self.guard,'functionDeclaration':'function(){this.close()}'})
        except Error:
            pass
        finally:
            try:
                self.client.detach()
            except Error:
                pass

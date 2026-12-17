"""Identify public posting controls locally; only fixed role names, state and observed IDs leave the browser."""
import re
from playwright.sync_api import Error

def explicit_forum(objective):
    """Interpret only a board designation from the trusted public task."""
    token = r'([A-Za-z0-9_][A-Za-z0-9_-]{0,63})'
    patterns = (r'(?<![A-Za-z0-9])(?:r|f)/'+token,
                r'\b(?:in|to|on)\s+(?:the\s+)?'+token+r'\s+(?:subreddit|forum)\b',
                r'\b(?:subreddit|forum)\s+(?:named|called)\s+'+token)
    names = {m[1].casefold():m[1] for pat in patterns for m in re.finditer(pat,objective,re.I)}
    return next(iter(names.values())) if len(names)==1 else ''


SCRIPT = r"""(task) => {
 const visible = el => !!el && !el.classList.contains('select2-hidden-accessible') && !!el.getClientRects().length && getComputedStyle(el).visibility !== 'hidden';
 const els = [...document.querySelectorAll('*')];
 const handles = {}, state = {};
 function unique(role, list) {
   const nodes=[...list].filter(visible);
   if(nodes.length===1) handles[role]=els.indexOf(nodes[0]);
   return nodes.length===1 ? nodes[0] : null;
 }
 const words = [task.toLowerCase()];
 function named(board){ return board && words.includes(board.toLowerCase()); }
 const forumFromPath = path => path.match(/^\/f\/([^/]+)(?:\/|$)/)?.[1] || path.match(/^\/submit\/([^/]+)\/?$/)?.[1];
 const current = forumFromPath(location.pathname);
 state.on_named_forum = !!current && !!named(current);
 const anchors=[...document.querySelectorAll('a[href]')].filter(a=>a.origin===location.origin && visible(a));
 function representative(role,list) {
    const urls=new Set(list.map(a=>a.href));
    if(urls.size===1) handles[role]=els.indexOf(list[0]);
 }
 const title=unique('title',document.querySelectorAll('textarea[name$="[title]"],input[name$="[title]"]'));
 const form=title?.form;
 state.composer=!!form;
 if(!form) {
   representative('open_named_forum',anchors.filter(a=>{const m=a.pathname.match(/^\/f\/([^/]+)\/?$/);return m && named(m[1]);}));
   const submits=anchors.filter(a=>/^\/(?:f\/[^/]+\/submit|submit)(?:\/|$)/.test(a.pathname));
   const scoped=submits.filter(a=>{return named(forumFromPath(a.pathname)) || named(new URL(a.href).searchParams.get('forum'));});
   representative('open_post_form',scoped.length?scoped:submits.filter(a=>!forumFromPath(a.pathname) && !new URL(a.href).searchParams.has('forum')));
 } else {
   const body=unique('body',form.querySelectorAll('textarea[name$="[body]"]'));
   const select=form.querySelector('select[data-forum-selector],select[name$="[forum]"]');
   const widget=select?.parentElement;
   const forum=unique('forum_selector',select && visible(select)?[select]:(widget?.querySelectorAll('input:not([type=hidden]),[role=combobox]')||[]));
   unique('forum_search',document.querySelectorAll('.select2-container--open input.select2-search__field'));
   const opt=document.querySelectorAll('.select2-results__option,[role=option],.ts-dropdown .option,.selectize-dropdown [data-value],.choices__item--choice');
   const candidates = [...opt].filter(el=>visible(el) && el.getAttribute('aria-disabled')!=='true' &&
       named((el.dataset.name || el.querySelector('.flex__grow')?.textContent || el.textContent || '').trim()));
   const option=unique('named_forum_option',candidates);
   if(option) unique('named_option_label',option.querySelectorAll('.flex__grow'));
   const search=document.querySelector('.select2-container--open input.select2-search__field');
   state.query_matches=!!search && named(search.value.trim())===true;
   state.highlighted_target=!!option && option.classList.contains('select2-results__option--highlighted') && document.activeElement===search;
   state.target_known=!!task;
   unique('publish',form.querySelectorAll('button[type=submit],input[type=submit],button:not([type])'));
   state.title_filled=!!title.value.trim();
   state.body_filled=!!body?.value.trim();
   state.forum_selected=select?!!select.value:!!current;
   state.named_forum_selected=select?named((select.selectedOptions[0]?.dataset.name || select.selectedOptions[0]?.textContent || '').trim())===true:state.on_named_forum;
 }
 return {handles,state};
}"""

def inspect_form(page,nodes,task):
    client=None
    try:
        result=page.evaluate(SCRIPT,task)
        by_backend={v.get('backend_id'):k for k,v in nodes.items() if re.fullmatch(r'[0-9]+',str(k))}
        client=page.context.new_cdp_session(page)
        doc=client.send('DOM.getDocument')['root']['nodeId']
        elements=client.send('DOM.querySelectorAll',{'nodeId':doc,'selector':'*'})['nodeIds']
        controls={}
        for role,index in result['handles'].items():
            if index<0 or index>=len(elements):continue
            backend=client.send('DOM.describeNode',{'nodeId':elements[index]})['node']['backendNodeId']
            if backend in by_backend:controls[role]=str(by_backend[backend])
        label=controls.pop('named_option_label',None)
        if label is not None:controls.setdefault('named_forum_option',label)
        return result['state'],controls
    except Error:
        return {},{}
    finally:
        if client is not None:client.detach()

class PostReceipt:
    """Tie one current text-post form to its server redirect and a visible post title."""
    def __init__(self, expected_board=None):
        self.expected_board=(expected_board or "").casefold()
        self.form=None
        self.sent=None
        self.target=None

    def snapshot(self,page):
        if self.sent is not None:return
        self.form=page.evaluate("""() => {
            const t=document.querySelector('textarea[name$="[title]"],input[name$="[title]"]');
            if(!t?.form || !t.value.trim())return null;
            const f=t.form;
            const opt=f.querySelector('select[name$="[forum]"]')?.selectedOptions[0];
            const board=opt?.dataset.name || opt?.textContent?.trim() || location.pathname.match(/^\\/(?:f|submit)\\/([^/]+)/)?.[1];
            return {action:f.action,title:t.value,board};
        }""")

    def binding_error(self,req,page,items):
        from urllib.parse import urlsplit
        if self.sent is not None:return 'already_sent'
        if not self.form:return 'form_missing'
        board=self.form.get('board')
        if not board:return 'board_missing'
        if self.expected_board and board.strip().casefold()!=self.expected_board:return 'board_mismatch'
        if req.method!='POST' or not req.is_navigation_request() or req.frame!=page.main_frame:return 'not_main_form'
        actual=urlsplit(req.url)
        expected=urlsplit(self.form['action'])
        if actual._replace(fragment='')!=expected._replace(fragment=''):return 'action_mismatch'
        if not re.fullmatch(r'/(?:f/[^/]+/submit|submit(?:/[^/]+)?)/?',actual.path):return 'not_post_form'
        titles=[val for key,val in items if key.endswith('[title]')]
        if len(titles)!=1:return 'title_count'
        # HTML form submission normalizes line endings to CRLF for a textarea.
        if titles[0].replace('\r\n','\n')!=self.form['title']:return 'title_mismatch'
        return None

    def accepts(self,req,page,items):
        return self.binding_error(req,page,items) is None

    def response(self,res):
        from urllib.parse import urljoin,urlsplit,unquote
        if self.sent is None or res.request!=self.sent or res.status not in (302,303):return
        u=urlsplit(urljoin(res.url,res.headers.get('location','')))
        old=urlsplit(res.url)
        m=re.fullmatch(r'/f/([^/]+)/(\d+)(?:/[^/]*)?/?',u.path)
        if m and (u.scheme,u.netloc)==(old.scheme,old.netloc) and unquote(m[1]).casefold()==self.form['board'].casefold():
            self.target=(u.scheme,u.netloc,m[1],m[2])

    def verified(self,page):
        if not self.target:return False
        from urllib.parse import urlsplit
        u=urlsplit(page.url)
        m=re.match(r'^/f/([^/]+)/(\d+)(?:/|$)',u.path)
        if not m or (u.scheme,u.netloc,m[1],m[2])!=self.target:return False
        return page.evaluate("""title=>[...document.querySelectorAll('h1,h2,.submission__title,.submission__link')]
            .some(el=>el.getClientRects().length && el.innerText.trim()===title.trim())""",self.form['title'])

def forum_action(state,controls,target):
    if not target or not state.get('composer') or state.get('named_forum_selected'):
        return None
    if 'named_forum_option' in controls:return 'click ['+controls['named_forum_option']+']'
    if state.get('highlighted_target'):return 'press [Enter]'
    if 'forum_search' in controls:
        if not state.get('query_matches'):
            return 'type ['+controls['forum_search']+'] ['+target+'] [0]'
        return None
    if 'forum_selector' in controls:return 'click ['+controls['forum_selector']+']'
    return None

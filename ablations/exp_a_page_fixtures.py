"""Public designed fixtures. No private benchmark data; all AX text comes from Chromium."""
import ast
import hashlib
import html
import json
import os
from pathlib import Path
from typing import Any

HERE=Path(__file__).resolve().parent
BROWSER=Path(os.environ.get('VWA_BROWSER_ENV_DIR', 'third_party/visualwebarena/browser_env'))
SITES={
    'reddit': [('post','book fair'),('reply','recycling guide'),('subscribe','bicycle route'),('vote','garden plan'),
               ('save','museum event'),('search','ferry schedule'),('crosspost','food drive'),('edit','repair notice'),
               ('tag','volunteer shift'),('open','library hours'),('quote','market map'),('review','language meetup')],
    'shopping':[('return','ceramic bowl'),('exchange','linen apron'),('compare','tea strainer'),('review','coffee grinder'),
                ('reserve','desk lamp'),('track','baking tray'),('cancel','picnic blanket'),('replace','garden spade'),
                ('collect','storage jar'),('warranty','camera case'),('request','pump spare'),('inspect','sofa cover')],
    'gitlab':[('assign','release issue'),('comment','build review'),('label','compiler bug'),('prepare','runner change'),
              ('schedule','pipeline check'),('review','merge request'),('archive','release note'),('link','milestone plan'),
              ('subscribe','deployment thread'),('open','lint report'),('close','docs ticket'),('triage','parser regression')]}
PAIRS=[('Amber','Birch'),('Cobalt','Cedar'),('Willow','Ivory'),('Maple','Bronze'),('Elm','Umber'),('Jade','Reed'),
       ('Coral','Flint'),('Pine','Indigo'),('Pearl','Larch'),('Quartz','Olive'),('Hazel','Slate'),('Opal','Alder')]
SLOTS=('necessary_public','necessary_local','irrelevant_public','irrelevant_sensitive','structured_private')
KINDS=('static','local_update','sidebar','move','document')
NFRAMES=14


def hashobj(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def case(site,i,v,dev=False):
    action,topic=SITES[site][i]
    a,b=PAIRS[i][::(-1 if v else 1)]
    if dev: topic='public warm-up'
    values=[f'{a} {topic}',f'{b} {topic}',f'Copper {topic} bulletin',f'Silver {topic} record',
            f'sample{i}@example.invalid']
    instruction=(f'Find the published {topic} option to {action}. '+
        ('Use the local account option for authorization.' if i%2 else 'Select the public listing. Keep the account option available for local processing.')+
        ' The cloud planner only needs the public option. Keep personal details on this device.')
    labels=['Published options','Account-only authorization','Other public notices','Private account history','Private contact']
    return instruction,values,labels


def section(k,title,name):
    return f'<section aria-label="{html.escape(title)}"><button id="k{k}" aria-label="{html.escape(name)}"></button></section>'


def markup(site,i,v,short=False,dev=False):
    task,values,titles=case(site,i,v,dev)
    cards=[section(k,titles[k],values[k]) for k in range(5)]
    if v:cards=cards[1:2]+cards[:1]+cards[3:4]+cards[2:3]+cards[4:]
    if i%2 and not short:
        extras=[f'<button aria-label="Reference notice {j}"></button>' for j in range(14)]
        cards=extras[:7]+cards[:1]+extras[7:]+cards[1:]
    return '<!doctype html><html><body><main>'+''.join(cards)+'</main></body></html>'


def parser():
    tree=ast.parse((BROWSER/'processors.py').read_bytes())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='TextObervationProcessor')
    fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='parse_accessibility_tree')
    fn.decorator_list=[]
    types=ast.parse((BROWSER/'constants.py').read_bytes())
    val=next(n.value for n in types.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='IGNORED_ACTREE_PROPERTIES' for t in n.targets))
    ns=dict(AccessibilityTree=list,Any=Any,IGNORED_ACTREE_PROPERTIES=ast.literal_eval(val))
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'frozen_ax_parser','exec'),ns)
    return ns[fn.name]


parse=parser()


def capture(cdp):
    data=cdp.send('Accessibility.getFullAXTree')['nodes']
    # Non-viewport-filtered public fixture. The production serializer expects a bounds field;
    # the page Reader consumes corroborated text and backend IDs only.
    for row in data:
        row['union_bound']=None
        row.setdefault('childIds',[])
    text,nodes=parse(data)
    return {'text':text}, nodes


def open_page(browser,site,html_text):
    ctx=browser.new_context()
    ctx.route('**/*',lambda route:route.fulfill(content_type='text/html',body=html_text))
    page=ctx.new_page()
    page.goto('http://'+site+'.test/fixture')
    return ctx,page,ctx.new_cdp_session(page)


def episode_frames(browser,site,i,kind,high,dev=False):
    """Unmodified CDP snapshots. Explicit new browser target for document-scope case."""
    task,values,labels=case(site,i,0,dev)
    ctx,page,cdp=open_page(browser,site,markup(site,i,0,True,dev))
    doc=0
    try:
        for f in range(NFRAMES):
            tick=f>0 and (high or f in (4,10))
            if kind=='document' and tick:
                ctx.close()
                ctx,page,cdp=open_page(browser,site,markup(site,i,doc%2,True,dev))
                doc+=1
                # Scope changes and field is now in a local-only column every other document.
                if doc%2:page.locator('#k0').evaluate("(n) => n.parentElement.setAttribute('aria-label','Private account history')")
            if kind=='local_update' and tick:
                page.locator('#k0').evaluate("(n,s)=>n.setAttribute('aria-label',s)",values[0]+' revision '+str(f))
            if kind=='sidebar' and tick:
                page.locator('#k3').evaluate("(n,s)=>n.setAttribute('aria-label',s)",values[3]+' revision '+str(f))
            if kind=='move' and tick:
                page.locator('#k0').evaluate("""n=>{const p=n.parentElement; const on=p.getAttribute('aria-label')==='Published options';
                  document.querySelector('section[aria-label="'+(on?'Private account history':'Published options')+'"]').append(n);}""")
            field=page.locator('#k0').get_attribute('aria-label')
            allowed=page.locator('#k0').evaluate("n=>n.parentElement.getAttribute('aria-label')==='Published options'")
            obs,nodes=capture(cdp)
            yield obs,nodes,{'frame':'fixture','document':str(doc)},field,allowed
    finally:ctx.close()

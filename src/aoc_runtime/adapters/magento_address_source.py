"""Authenticated current-account source for the registered address form.

Only local GETs through the logged-in browser context are used. DOM controls are
compared to the original server form; neither a page instruction nor an outgoing
POST can mint source authority. Values remain in memory.
"""
from dataclasses import dataclass, field
from hashlib import sha256
from html.parser import HTMLParser
import re
import json
from urllib.parse import urljoin, urlsplit

FIELDS=frozenset(('form_key','success_url','error_url','firstname','lastname','company',
    'telephone','street[0]','street[1]','country_id','region_id','region','city','postcode'))


class AddressSourceError(ValueError):
    def __init__(self, code, field_names=()):
        super().__init__(code)
        self.field_names=tuple(sorted({name if name in FIELDS else 'UNREGISTERED_FIELD' for name in field_names}))


class _SourceHTML(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links=[];self.forms=[];self.active=None;self.select=None;self.option=None;self.textarea=None;self.init_scripts=[];self.script=None;self.controls={}
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=='script' and a.get('type')=='text/x-magento-init':self.script=''
        if tag=='a' and a.get('href'):self.links.append(a['href'])
        if tag=='form':
            if self.active is not None:raise ValueError('legacy_address_nested_form')
            if a.get('id')=='form-validate':
                self.active={'attributes':a,'fields':{}};self.forms.append(self.active)
            return
        if self.active is None:return
        name=a.get('name')
        if name and tag in ('input','select','textarea'):
            self.controls[name]=a
        if tag=='input' and name and 'disabled' not in a:
            kind=a.get('type','text').lower()
            if kind in ('button','submit','reset'):return
            if kind=='file':raise ValueError('legacy_address_file_control')
            if kind in ('checkbox','radio') and 'checked' not in a:return
            self._add(name,a.get('value','on' if kind in ('checkbox','radio') else ''))
        elif tag=='select' and name and 'disabled' not in a:
            if 'multiple' in a:raise ValueError('legacy_address_multi_select')
            self.select={'name':name,'options':[]}
        elif tag=='option' and self.select is not None:
            self.option={'value':a.get('value'),'text':'','selected':'selected' in a,'disabled':'disabled' in a}
        elif tag=='textarea' and name and 'disabled' not in a:self.textarea=[name,'']
    def handle_data(self,data):
        if self.script is not None:self.script+=data
        if self.option is not None:self.option['text']+=data
        if self.textarea is not None:self.textarea[1]+=data
    def handle_endtag(self,tag):
        if tag=='script' and self.script is not None:
            self.init_scripts.append(self.script);self.script=None
        if tag=='option' and self.option is not None:
            self.select['options'].append(self.option);self.option=None
        if tag=='select' and self.select is not None:
            options=self.select['options'];selected=[x for x in options if x['selected']]
            if len(selected)>1:raise ValueError('legacy_address_select_ambiguous')
            selected=selected or options[:1]
            value='' if not selected else selected[0]['value'] if selected[0]['value'] is not None else selected[0]['text']
            self._add(self.select['name'],value);self.select=None
        if tag=='textarea' and self.textarea is not None:
            self._add(*self.textarea);self.textarea=None
        if tag=='form':self.active=None
    def _add(self,name,value):
        if name in self.active['fields']:raise ValueError('legacy_address_source_duplicate_field')
        self.active['fields'][name]=value


def _unique_json(pairs):
    result={}
    for key,value in pairs:
        if key in result:raise ValueError('legacy_address_init_duplicate_key')
        result[key]=value
    return result


def _apply_region_initializer(document,form):
    declarations=[]
    for raw in document.init_scripts:
        data=json.loads(raw,object_pairs_hook=_unique_json)
        if type(data) is not dict:raise ValueError('legacy_address_init_invalid')
        components=data.get('#country',{})
        if type(components) is not dict:raise ValueError('legacy_address_region_init_invalid')
        for component in ('regionUpdater','directoryRegionUpdater'):
            if component in components:declarations.append((component,components[component]))
    if not declarations:return
    if len(declarations)!=1:raise ValueError('legacy_address_region_init_ambiguous')
    component,options=declarations[0]
    expected={'regionListId':'#region_id','regionInputId':'#region','postcodeId':'#zip','form':'#form-validate'}
    controls={'country_id':'country','region_id':'region_id','region':'region','postcode':'zip'}
    if (type(options) is not dict or any(options.get(k)!=v for k,v in expected.items())
            or any(document.controls.get(k,{}).get('id')!=v for k,v in controls.items())):
        raise ValueError('legacy_address_region_init_target_mismatch')
    region=options.get('defaultRegion')
    regions=options.get('regionJson')
    country=form['fields'].get('country_id')
    if type(region) is not str or not re.fullmatch(r'[0-9]+',region):
        raise ValueError('legacy_address_region_default_type_invalid')
    if type(regions) is not dict:
        raise ValueError('legacy_address_region_map_type_invalid')
    # Zero explicitly denotes no stored region in the server initialization.
    if region=='0':
        form['fields']['region_id']=''
        return
    country_regions=regions.get(country)
    if component=='regionUpdater':
        members=set(country_regions) if type(country_regions) is dict and all(type(v) is dict for v in country_regions.values()) else set()
    else:
        if type(country_regions) not in (dict,list):
            raise ValueError('legacy_address_region_not_in_source_country')
        entries=country_regions.values() if type(country_regions) is dict else country_regions
        members=set()
        for entry in entries:
            if (type(entry) is not dict or type(entry.get('id')) not in (str,int)
                    or not re.fullmatch(r'[0-9]+',str(entry['id']))):
                raise ValueError('legacy_address_region_entry_invalid')
            identifier=str(entry['id'])
            if identifier in members:raise ValueError('legacy_address_region_entry_duplicate')
            members.add(identifier)
    if region not in members:raise ValueError('legacy_address_region_not_in_source_country')
    form['fields']['region_id']=region


@dataclass(frozen=True)
class AuthenticatedAddressSource:
    action_url: str = field(repr=False)
    document_url: str = field(repr=False)
    response_sha256: str
    fields: tuple[tuple[str,str],...] = field(repr=False)
    owned_address_count: int


def _record(origin,url):
    parsed=urlsplit(url);base=urlsplit(origin)
    match=re.fullmatch(r'/customer/address/edit/id/([0-9]+)/?',parsed.path)
    if (base.scheme!='http' or base.hostname!='127.0.0.1' or base.path or base.query or base.fragment
            or parsed.scheme+'://'+parsed.netloc!=origin or parsed.query or parsed.fragment
            or parsed.username or parsed.password or not match):
        raise ValueError('legacy_address_document_scope')
    return match.group(1)


def verify_address_source(*,origin,document_url,account_html,form_html,live_fields):
    record=_record(origin,document_url)
    account=_SourceHTML();account.feed(account_html);account.close()
    owned={urljoin(origin+'/',href) for href in account.links}
    if document_url not in owned:raise ValueError('legacy_address_record_not_owned')
    document=_SourceHTML();document.feed(form_html);document.close()
    if len(document.forms)!=1:raise ValueError('legacy_address_source_form_ambiguous')
    form=document.forms[0];attrs=form['attributes'];action=urljoin(document_url,attrs.get('action',''))
    expected=origin+'/customer/address/formPost/id/'+record+'/'
    if (action!=expected or attrs.get('method','get').lower()!='post'
            or attrs.get('enctype','application/x-www-form-urlencoded')!='multipart/form-data'):
        raise ValueError('legacy_address_source_target_mismatch')
    if (type(live_fields) is not tuple or any(type(pair) is not tuple or len(pair)!=2
            or any(type(v) is not str for v in pair) for pair in live_fields)
            or len(dict(live_fields))!=len(live_fields)):
        raise ValueError('legacy_address_live_fields_invalid')
    _apply_region_initializer(document,form)
    fields=dict(live_fields)
    if (not {'form_key','street[0]','postcode'}<=fields.keys() or not fields['form_key']
            or not fields.keys()<=FIELDS or any(form['fields'].get(k)!=v for k,v in fields.items())):
        missing={'form_key','street[0]','postcode'}-fields.keys()
        mismatched={k for k,v in fields.items() if k not in FIELDS or form['fields'].get(k)!=v}
        raise AddressSourceError('legacy_address_live_source_mismatch', missing|mismatched)
    digest=sha256((account_html+'\x00'+form_html).encode()).hexdigest()
    records={m.group(1) for url in owned
             if (m:=re.fullmatch(re.escape(origin)+r'/customer/address/edit/id/([0-9]+)/?',url))}
    return AuthenticatedAddressSource(action,document_url,digest,live_fields,len(records))


def fetch_address_source(page,*,origin,live_fields):
    document_url=page.url
    _record(origin,document_url)
    bodies=[]
    for url in (origin+'/customer/address/',document_url):
        response=page.context.request.get(url,max_redirects=0,timeout=30000)
        try:
            if response.status!=200 or response.url!=url:raise ValueError('legacy_address_response_not_authenticated')
            bodies.append(response.text())
        finally:response.dispose()
    if page.url!=document_url:raise ValueError('legacy_address_document_changed')
    return verify_address_source(origin=origin,document_url=document_url,account_html=bodies[0],form_html=bodies[1],live_fields=live_fields)

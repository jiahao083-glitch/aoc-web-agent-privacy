"""Phase-bound exact reads from verified task metadata, never from page/Planner text.

The trusted loader is the sole issuer. No reference release or write permission
is created. URL material stays local; the signed descriptor binds both phases.
"""
from dataclasses import dataclass, field
import json
from urllib.parse import urlsplit
from .contracts import CanonicalTaskContext, SourceUnit
from .source_authorization import SourceAuthorizationPolicy, issue_source_authorization, verify_source_authorization


def _policy(task_policy):
    return SourceAuthorizationPolicy('trusted.task.read','v1','process.local',
        ('trusted.local.task.read',),('trusted_resource_read',),task_policy.max_ttl_seconds)


def _context(task_context, start_url, evaluation_urls):
    source = SourceUnit.from_text(source_id='trusted.read.resources',membership='trusted.local.task.read',
        text=json.dumps({'task_context':task_context.context_sha256,'start':start_url,
                         'evaluation':evaluation_urls},sort_keys=True))
    return CanonicalTaskContext(task_context.task_id,task_context.session_id,
        'trusted_resource_read','browser','trusted.read.resources',(source,))


@dataclass(frozen=True)
class TrustedTaskReads:
    task_context: CanonicalTaskContext
    task_receipt: object
    start_url: str = field(repr=False)
    evaluation_urls: tuple[str, ...] = field(repr=False)
    read_receipt: object


def _check_resource(url, origin):
    if type(url) is not str or any(ord(c)<=32 or ord(c)==127 for c in url) or '\\' in url:
        raise ValueError('trusted_read_resource_invalid')
    parsed = urlsplit(url)
    if (parsed.scheme!='http' or parsed.hostname!='127.0.0.1'
            or parsed.scheme+'://'+parsed.netloc!=origin or parsed.username is not None
            or parsed.password is not None or parsed.fragment):
        raise ValueError('trusted_read_resource_invalid')


def issue_trusted_task_reads(*,task_context,task_receipt,task_policy,secret,config,origin,now_epoch):
    verify_source_authorization(receipt=task_receipt,context=task_context,
        policy=task_policy,secret=secret,now_epoch=now_epoch)
    # HTTP requests omit DOM fragments, including GitLab's in-page note anchors.
    start = config['start_url'].split('#', 1)[0]
    _check_resource(start,origin)
    urls = {start}
    for target in config['eval']['program_html']:
        url = target['url']
        # Preserve existing behavior for dynamic targets: no new authority.
        if url=='last' or url.startswith('func'):continue
        url = url.split('#', 1)[0]
        _check_resource(url,origin)
        urls.add(url)
    urls = tuple(sorted(urls))
    receipt = issue_source_authorization(context=_context(task_context,start,urls),
        source_id='trusted.read.resources',policy=_policy(task_policy),secret=secret,
        now_epoch=now_epoch,ttl_seconds=int(task_receipt.expires_at_epoch-now_epoch))
    return TrustedTaskReads(task_context,task_receipt,start,urls,receipt)


def allows_trusted_task_read(*,grant,current_context,task_policy,secret,phase,url,method,body,
                            main_frame_navigation,now_epoch):
    if (method!='GET' or body not in (None,'') or main_frame_navigation is not True
            or phase not in ('INITIAL_NATIVE_NAVIGATION','OFFICIAL_EVALUATION')):
        return False
    covered = url==grant.start_url if phase=='INITIAL_NATIVE_NAVIGATION' else url in grant.evaluation_urls
    if not covered:return False
    if current_context!=grant.task_context:
        raise ValueError('trusted_read_context_mismatch')
    verify_source_authorization(receipt=grant.task_receipt,context=current_context,
        policy=task_policy,secret=secret,now_epoch=now_epoch)
    verify_source_authorization(receipt=grant.read_receipt,
        context=_context(current_context,grant.start_url,grant.evaluation_urls),
        policy=_policy(task_policy),secret=secret,now_epoch=now_epoch)
    return True


def navigation_failure_code(error):
    """Classify transient in-memory browser text; never persist the text itself."""
    if not error:return 'NONE'
    for native,code in [('net::ERR_CONNECTION_REFUSED','CONNECTION_REFUSED'),
                        ('net::ERR_CONNECTION_RESET','CONNECTION_RESET'),
                        ('net::ERR_TIMED_OUT','NETWORK_TIMEOUT'),('net::ERR_NAME_NOT_RESOLVED','DNS_FAILURE'),
                        ('net::ERR_ABORTED','NET_ABORTED'),('net::ERR_FAILED','NET_FAILED')]:
        if native in error:return code
    if 'Timeout' in error or 'timeout' in error:return 'TIMEOUT'
    return 'UNCLASSIFIED'

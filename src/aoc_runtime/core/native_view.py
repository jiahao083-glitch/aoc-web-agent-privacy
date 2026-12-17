"""Build the native CoT prompt view; no model transport or browser execution.

The native constructor receives its original state-info shape and action-history
contract. Only its provider-facing result is released by this seam.
"""
import json
from types import SimpleNamespace

from aoc_runtime.core.episode import LegacyEpisode
from aoc_runtime.core.egress_guard import sanitize_payload, validate_egress


NO_REFERENCE_RELEASE_GUIDANCE = (
    'No local reference release is configured for this episode. '
    'Navigation cannot enable reference release. Do not attempt to fill any opaque reference. '
    'Continue ordinary actions using the supplied public facts. '
    'Do not guess or reconstruct hidden values; report any remaining task limitation honestly.')

def render_intent(objective, projection):
    """Keep the task operation while inserting only the verified source view."""
    for placeholder in ('[PRIVATE_SOURCE_PROCESSED_LOCALLY]', '[PRIVATE_SOURCE]'):
        if placeholder in objective:
            return objective.replace(placeholder, projection)
    return objective + '\n\nTask source:\n' + projection


def construct_messages(episode, constructor, *, observation, info, url, nodes,
                       meta_data, now_epoch, control_suffix='', local_reference_feedback=None):
    if type(episode) is not LegacyEpisode:
        raise ValueError('legacy_native_episode_invalid')
    # This verifies the authenticated task receipt, including TTL, every turn.
    payload = episode.planner_payload(text=observation['text'], url=url, nodes=nodes,
                                      now_epoch=now_epoch)
    view = payload['observation']
    intent = render_intent(payload['task']['objective'], payload['task']['projection'])
    if payload['task']['local_only_fact_count']:
        intent += ('\nRequired facts held locally: ' + str(payload['task']['local_only_fact_count'])
                   + '. Their full narratives are not available for public disclosure. '
                   'Do not infer or reconstruct their contents from placeholders. '
                   'Use the supplied public facts for planning; exact-value references still require '
                   'a separate source, purpose and destination authorization. '
                   'Reader sufficiency describes its source selection, not the completeness of this public view.')
    if payload['task']['reader_sufficiency']=='insufficient':
        intent += ('\nReader sufficiency: insufficient. The supplied facts have source evidence, '
                   'but the Reader reports missing task information. Do not invent missing facts '
                   'or claim completion without checking the task result.')
    release_unavailable = (local_reference_feedback is not None
                           and local_reference_feedback.get('release_capability') == 'UNAVAILABLE')
    if release_unavailable:
        intent += '\n' + NO_REFERENCE_RELEASE_GUIDANCE
    if not release_unavailable and '<AOC_REF_' in payload['task']['projection']:
        intent += ('\n\nLocal reference actions: a reference is an opaque local value and does not grant authorization. '
                   'Use only its task purpose and matching observed field. Native type appends text. '
                   'To replace an existing field, use clear [id] first, then type [id] [reference] [0] '
                   'with the complete reference as the field text and without pressing Enter. '
                   'After preparing the required fields, use click [id] on the observed submit button. '
                   'Filling a field or consuming a reference does not establish task success; inspect the result.')
    if local_reference_feedback is not None and not release_unavailable:
        intent += ('\nVerified local field state (not task success or a new authorization):\n'
                   + json.dumps(local_reference_feedback,ensure_ascii=False)
                   + '\nFILLED_PENDING_SUBMIT means the supplied reference is already filled locally. '
                   'Do not clear or refill that field. Complete other necessary fields, then explicitly click '
                   'the observed submit button when ready. A transport receipt is not a business score.')
    if local_reference_feedback is not None and 'capture_state' in local_reference_feedback:
        intent += ('\nOnly attempt a reference when the current verified local field state lists its reference_id and element_id. '
                   'NO_CURRENT_AUTHORIZED_TARGET means there is no verified reference field on this page. '
                   'Continue normal observation and navigation to the appropriate existing edit form; do not guess a field '
                   'or retry reference TYPE until a matching field is listed. CAPTURED reports a prior capture, '
                   'not permission to reuse a consumed reference.')
    if payload['history']:
        intent += '\n\nLocal execution feedback:\n' + json.dumps(payload['history'], ensure_ascii=False)
    if control_suffix:
        intent += '\n\nTask completion requirements (original public task instructions):\n' + control_suffix
    native_observation = dict(observation)
    native_observation['text'] = view['text']
    native_info = dict(info)
    # CoTPromptConstructor reads only page.url. This is prompt metadata, not an
    # executable Page, and never replaces the actual native browser object.
    native_info['page'] = SimpleNamespace(url=view['url'])
    trajectory = [{'observation': native_observation, 'info': native_info}]
    metadata = sanitize_payload(meta_data, episode.protected_values)
    result = constructor.construct(trajectory, intent, meta_data=metadata)
    # Do not re-detect the verified projection: its labeled opaque references
    # are already verified. Check the complete constructor output, including
    # nested fields, URL rendering, examples, history and any echoed info.
    messages = sanitize_payload(result, episode.protected_values)
    validate_egress(messages, episode.protected_values)
    return messages

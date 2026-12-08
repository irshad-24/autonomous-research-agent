"""Provider-safe JSON structure and sanitized error diagnostics.

Pydantic remains the authoritative validation layer (lengths, patterns etc.).
"""
import re

STRICT_MODELS = {'openai/gpt-oss-20b', 'openai/gpt-oss-120b'}


def response_format_for(schema, model):
    if model not in STRICT_MODELS:
        return None
    root = schema.model_json_schema()
    def convert(node, stack=()):
        if '$ref' in node:
            ref = node['$ref']
            if not ref.startswith('#/$defs/') or ref in stack:
                raise ValueError('Unsupported recursive or external schema reference.')
            return convert(root['$defs'][ref.split('/')[-1]], (*stack, ref))
        if 'anyOf' in node:
            return {'anyOf': [convert(x, stack) for x in node['anyOf']]}
        kind = node.get('type')
        if kind == 'object':
            props = {k: convert(v, stack) for k, v in node.get('properties', {}).items()}
            return {'type':'object', 'properties':props, 'required':list(props), 'additionalProperties':False}
        if kind == 'array':
            return {'type':'array','items':convert(node['items'], stack)}
        if kind not in ('string','boolean','integer','number','null'):
            raise ValueError('Unsupported provider schema type.')
        out = {'type':kind}
        if 'enum' in node: out['enum'] = node['enum']
        if 'const' in node: out['enum'] = [node['const']]
        return out
    return {'type':'json_schema','json_schema':{'name':schema.__name__, 'strict':True, 'schema':convert(root)}}


KNOWN_CODES = {'context_length_exceeded','prompt_too_long','json_validate_failed','invalid_json',
    'failed_generation','tool_use_failed','invalid_request_error','invalid_value','unsupported_value',
    'invalid_schema','invalid_json_schema','model_not_found','content_filter','rate_limit_exceeded',
    'insufficient_quota','invalid_api_key','permission_denied','server_error'}


def safe_provider_error(exc):
    body = getattr(exc, 'body', None)
    if not isinstance(body, dict): body = {}
    error = body.get('error', body)
    if not isinstance(error, dict): error = {}
    code = error.get('code') or getattr(exc, 'code', None)
    code = code if isinstance(code, str) and code in KNOWN_CODES else 'unknown'
    # Inspect message locally for categories, never print the raw message or failed_generation.
    msg = error.get('message','')
    msg = msg.lower() if isinstance(msg,str) else ''
    if code in ('context_length_exceeded','prompt_too_long') or any(x in msg for x in ('context length','context window','too many tokens','maximum context','prompt is too long')):
        category = 'input_size'
    elif code in ('invalid_schema','invalid_json_schema') or 'invalid json schema' in msg or 'invalid schema' in msg:
        category = 'schema_configuration'
    elif code in ('json_validate_failed','invalid_json','failed_generation') or any(x in msg for x in ('failed to generate json','generated json does not match','failed to validate json','failed to generate a valid','failed to generate structured')):
        category = 'output_validation'
    else:
        category = 'other'
    return code, category


def recoverable_output_error(exc):
    for error in (exc, exc.__cause__, exc.__context__):
        if error is None: continue
        status = getattr(error,'provider_status',None) or getattr(error,'status_code',None)
        if status != 400: continue
        category = getattr(error,'provider_category',None) or safe_provider_error(error)[1]
        if category in ('input_size','output_validation'):
            return True
    return False

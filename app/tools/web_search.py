"""Tavily REST adapter: only the fixed provider endpoint is contacted."""
from datetime import datetime, timezone
from hashlib import sha256
from urllib.parse import urlsplit, urlunsplit
import re
import httpx
from app.schemas.evidence import Source

class SearchError(RuntimeError):
    pass


def canonical_url(value: str) -> str | None:
    try:
        parts = urlsplit(value)
        if parts.scheme not in ('http', 'https') or not parts.hostname or parts.username or parts.password:
            return None
        if any(c.isspace() or c in '<>"`\\' for c in value):
            return None
        return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path or '/', parts.query, ''))
    except ValueError:
        return None

# Deliberately support a simple, explicit site:host syntax. Multiple sites form
# an allowlist (OR), not a request to match all sites simultaneously.
_SITE = re.compile(r"(?<![\w-])site:([a-z0-9](?:[a-z0-9.-]*[a-z0-9])?\.[a-z]{2,})(?![a-z0-9.-])", re.I)


def split_search_scope(query):
    domains = list(dict.fromkeys(m.group(1).lower() for m in _SITE.finditer(query)))
    if len(domains) > 6:
        raise SearchError('At most six site: domains are supported.')
    text = _SITE.sub(' ', query)
    # Remove standalone OR introduced between site filters, not OR within words.
    text = ' '.join(text.split()).strip()
    if domains:
        text = re.sub(r'^(?:OR\s+)|(?:\s+OR)$', '', text, flags=re.I).strip()
    return text, domains


def matches_domain(url, domains):
    if not domains:
        return True
    host = (urlsplit(url).hostname or '').lower().rstrip('.')
    return any(host == d or host.endswith('.' + d) for d in domains)


def scoped_query(text, domains):
    suffix = ' '.join('site:' + d for d in domains)
    if len(suffix) >= 499:
        raise SearchError('Domain filters exceed the search query limit.')
    return (text[:500-len(suffix)-(1 if suffix else 0)].strip() + (' ' + suffix if suffix else '')).strip()


def apply_user_scope(query, allowed_domains):
    text, proposed = split_search_scope(query)
    if not allowed_domains:
        return scoped_query(text, proposed)
    # A task may narrow the user allowlist but cannot broaden it.
    selected = [d for d in proposed if d in allowed_domains]
    return scoped_query(text, selected or allowed_domains)


def alternate_query(query):
    text, domains = split_search_scope(query)
    # Retain date, geographic, product and site constraints. Relax only quoting.
    simpler = ' '.join(text.replace('"', '').replace('“', '').replace('”', '').split())
    if simpler == text:
        simpler += ' documentation' if domains else ' overview'
    return scoped_query(simpler, domains)

class TavilySearch:
    def __init__(self, api_key: str, *, transport=None, max_results: int = 3, timeout: float = 30):
        if not api_key.strip():
            raise SearchError('Tavily API key is not configured.')
        if not 1 <= max_results <= 5:
            raise ValueError('max_results must be between 1 and 5.')
        self.api_key = api_key
        self.transport = transport
        self.max_results = max_results
        self.timeout = timeout

    def search(self, query: str) -> list[Source]:
        text, domains = split_search_scope(query)
        if not text:
            raise SearchError('Search query must contain search terms.')
        try:
            with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
                response = client.post('https://api.tavily.com/search',
                    headers={'Authorization': f'Bearer {self.api_key}'},
                    json={'query': text, 'search_depth': 'basic',
                          'max_results': self.max_results, 'include_answer': False,
                          'include_raw_content': False, 'auto_parameters': False,
                          'include_published_date': True,
                          **({'include_domains': domains} if domains else {})})
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPStatusError as exc:
            raise SearchError(f'Tavily returned HTTP {exc.response.status_code}.') from None
        except (httpx.RequestError, ValueError):
            raise SearchError('Tavily request failed or returned invalid JSON.') from None
        if not isinstance(data, dict) or not isinstance(data.get('results'), list):
            raise SearchError('Unexpected Tavily response format.')
        found = {}
        now = datetime.now(timezone.utc).isoformat()
        for row in data['results'][:self.max_results]:
            if not isinstance(row, dict):
                continue
            url = canonical_url(str(row.get('url') or ''))
            content = str(row.get('content') or '').strip()[:1800]
            if not url or not content or not matches_domain(url, domains):
                continue
            # Distinct snippets from the same page retain their own evidence IDs.
            sid = 'S' + sha256((url+'\n'+content).encode()).hexdigest()[:16]
            score = row.get('score')
            found[sid] = Source(source_id=sid, url=url,
                title=str(row.get('title') or url)[:200], content=content,
                score=float(score) if isinstance(score,(int,float)) else None,
                published_date=str(row['published_date']) if row.get('published_date') else None,
                retrieved_at=now)
        return list(found.values())

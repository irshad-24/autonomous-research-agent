"""Restricted MCP client: only the configured server and the web_search tool are permitted."""
import asyncio
import json
import logging
from app.schemas.evidence import Source
from app.tools.web_search import SearchError, canonical_url


logger = logging.getLogger(__name__)

def parse_sources(payload):
    if not isinstance(payload, dict) or not isinstance(payload.get('sources'), list):
        raise SearchError('Invalid MCP search payload.')
    if len(payload['sources']) > 5:
        raise SearchError('MCP result exceeds source limit.')
    try:
        sources = [Source.model_validate(item) for item in payload['sources']]
        if any(not canonical_url(s.url) or not s.content or len(s.content)>1800 for s in sources):
            raise ValueError('Invalid source')
    except (ValueError, TypeError):
        raise SearchError('Invalid MCP source.') from None
    return sources


class MCPSearch:
    def __init__(self, url):
        self.url = url

    async def _call(self, query):
        from mcp import ClientSession
        from mcp.client.streamable_http import streamablehttp_client
        async with streamablehttp_client(self.url) as (reader, writer, _):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                result = await session.call_tool('web_search', {'query': query})
                if result.isError:
                    raise SearchError('MCP web search failed.')
                payload = result.structuredContent
                if payload is None:
                    texts = [c.text for c in result.content if c.type == 'text']
                    if len(texts) != 1:
                        raise SearchError('Unexpected MCP response.')
                    payload = json.loads(texts[0])
                return parse_sources(payload)

    def search(self, query):
        try:
            sources = asyncio.run(asyncio.wait_for(self._call(query), timeout=50))
            logger.info("MCP web_search completed | sources=%s", len(sources))
            return sources
        except SearchError:
            raise
        except Exception:
            raise SearchError('MCP transport or tool unavailable.') from None

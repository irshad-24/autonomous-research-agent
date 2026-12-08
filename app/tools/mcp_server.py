"""Internal MCP server providing one bounded read-only tool."""
import os
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from app.tools.web_search import TavilySearch

mcp = FastMCP('Research tools', host='0.0.0.0', port=8082,
              stateless_http=True, json_response=True,
              transport_security=TransportSecuritySettings(
                  enable_dns_rebinding_protection=True,
                  allowed_hosts=['mcp:8082','127.0.0.1:8082','localhost:8082'],
                  allowed_origins=['http://mcp:8082','http://127.0.0.1:8082']))

@mcp.tool()
def web_search(query: str) -> dict:
    """Search the web for a focused research query and return at most three evidence excerpts."""
    query = query.strip()
    if not 1 <= len(query) <= 500:
        raise ValueError('Search query must be 1–500 characters.')
    search = TavilySearch(os.environ.get('TAVILY_API_KEY', ''))
    return {'sources': [s.model_dump(mode='json') for s in search.search(query)]}

if __name__ == '__main__':
    mcp.run(transport='streamable-http')

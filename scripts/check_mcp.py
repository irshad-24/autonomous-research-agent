"""Discover the permitted MCP tool without consuming any web-search credits."""
import asyncio
import os
from dotenv import load_dotenv

async def check():
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client
    async with streamablehttp_client(os.environ['RESEARCH_MCP_URL']) as (reader, writer, _):
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            tools = await session.list_tools()
            names = [tool.name for tool in tools.tools]
            assert names == ['web_search'], names
            print('MCP handshake and tool discovery successful:', names)

if __name__ == '__main__':
    load_dotenv()
    asyncio.run(asyncio.wait_for(check(), timeout=30))

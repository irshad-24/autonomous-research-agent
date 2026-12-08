"""No-credit smoke test against an existing persistent execution."""
import argparse
import os
import httpx
from uuid import UUID

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('execution_id', type=UUID)
    parser.add_argument('--url', default=os.getenv('RESEARCH_API_URL', 'http://127.0.0.1:18000'))
    args = parser.parse_args()
    with httpx.Client(base_url=args.url, timeout=20, trust_env=False) as client:
        health=client.get('/health'); health.raise_for_status()
        print('API:',health.json()['status'])
        detail=client.get(f'/runs/{args.execution_id}'); detail.raise_for_status()
        view=detail.json()
        print('Saved run:',view['execution_id'],view['status'])
        print('Summary:',view['summary'])
        history=client.get(f'/runs/{args.execution_id}/history'); history.raise_for_status()
        print('Checkpoints:',len(history.json()))
        report=client.get(f'/runs/{args.execution_id}/report'); report.raise_for_status()
        pdf=client.get(f'/runs/{args.execution_id}/pdf'); pdf.raise_for_status()
        assert pdf.content.startswith(b'%PDF-') and report.text.strip()
        print('Markdown and PDF retrieval successful. PDF bytes:',len(pdf.content))

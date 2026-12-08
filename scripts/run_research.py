"""Run from the repository root: python -m scripts.run_research 'question'."""
import sys
import os
from dotenv import load_dotenv
from pathlib import Path
from app.core.logging import configure_logging
from app.graph.research_workflow import run_research

if __name__=='__main__':
    load_dotenv()
    configure_logging()
    question=' '.join(sys.argv[1:]).strip()
    if not question: raise SystemExit('Supply a research question.')
    result=run_research(question,depth=os.getenv("RESEARCH_DEPTH","standard").lower())
    print('Run:',result['run_id'],'Status:',result['status'])
    print('Nodes:',result['completed_nodes'])
    for item in result.get('findings',[]):
        print(item['task_id'],item['status'],'sources:',len(item['sources']))
    print('Metrics:',result.get('metrics',[]))
    if 'report_markdown' in result:
        target=Path('reports')/(result['run_id']+'.md')
        target.parent.mkdir(exist_ok=True)
        target.write_text(result['report_markdown'],encoding='utf-8')
        print('Report:',target)
    elif 'result' in result:
        print(result['result']['content'])

"""Index a previously saved report without any new LLM or web search calls."""
import argparse
from uuid import UUID
from app.memory.history_memory import HistoryMemory
from app.services.managed_runs import get_run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('execution_id', type=UUID)
    args = parser.parse_args()
    view = get_run(args.execution_id)
    state = view['state']
    if state.get('status') not in ('completed', 'partial') or not state.get('report_markdown'):
        raise SystemExit('No eligible report to index.')
    memory = HistoryMemory()
    memory.remember(str(args.execution_id), state)
    print('Stored research topics:', memory.count())
    print('Retrieved memory:', memory.recall(view['query']))


if __name__ == '__main__':
    main()

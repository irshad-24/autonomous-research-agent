"""Dependency-aware bounded concurrent execution; no hidden retries."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from app.schemas.evidence import TaskFinding


def execute_plan(plan, researcher, max_workers: int = 3) -> list[TaskFinding]:
    if not 1 <= max_workers <= 6:
        raise ValueError('max_workers must be between 1 and 6.')
    tasks = {t.task_id:t for t in plan.tasks}
    results = {}
    pending = set(tasks)
    priority = {'high':0, 'medium':1, 'low':2}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        while pending:
            ready = sorted((tasks[i] for i in pending if all(d in results for d in tasks[i].depends_on)),
                           key=lambda t:(priority[t.priority], t.task_id))
            if not ready:
                raise ValueError('Plan has unresolved dependencies.')
            futures = {}
            for t in ready:
                if any(results[d].status != 'completed' for d in t.depends_on):
                    results[t.task_id] = TaskFinding(task_id=t.task_id, search_query=t.search_query,
                        status='blocked', error='Prerequisite task did not collect evidence.')
                else:
                    futures[t.task_id] = pool.submit(copy_context().run, researcher.research, t)
            for task_id, future in futures.items():
                results[task_id] = future.result()
            pending.difference_update(t.task_id for t in ready)
    return [results[t.task_id] for t in plan.tasks]

"""Per-run persistence of successful report drafting/review calls.

Stored separately from LangGraph state so an interrupted report node can reuse
validated earlier calls. Never reuse outputs across different research runs.
"""
import hashlib
import json
import os

DDL = '''CREATE TABLE IF NOT EXISTS research_report_steps (
    run_id text NOT NULL, step_key text NOT NULL, result jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY(run_id, step_key)
)'''


class ReportCheckpointStore:
    def __init__(self, uri, run_id):
        self.uri = uri
        self.run_id = str(run_id)

    def key(self, stage, schema, instruction, data):
        value = {'version':1,'model':os.getenv('LLM_MODEL','openai/gpt-oss-20b'),
                 'stage':stage,'schema':schema.model_json_schema(),'instruction':instruction,'input':data}
        return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,default=str).encode()).hexdigest()

    def load(self, key):
        import psycopg
        with psycopg.connect(self.uri) as conn:
            row = conn.execute('SELECT result FROM research_report_steps WHERE run_id=%s AND step_key=%s', (self.run_id,key)).fetchone()
        return row[0] if row else None

    def save(self, key, result):
        import psycopg
        from psycopg.types.json import Jsonb
        with psycopg.connect(self.uri) as conn:
            conn.execute('INSERT INTO research_report_steps (run_id,step_key,result) VALUES (%s,%s,%s) ON CONFLICT (run_id,step_key) DO NOTHING', (self.run_id,key,Jsonb(result)))

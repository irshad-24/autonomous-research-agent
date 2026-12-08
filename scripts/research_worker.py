"""Run on Linux (Docker); one worker limits competing model calls."""
from dotenv import load_dotenv
from app.core.logging import configure_logging
from app.services.background_jobs import QUEUE_NAME, connection

if __name__ == '__main__':
    load_dotenv()
    configure_logging()
    from rq import Worker
    from rq.serializers import JSONSerializer
    # Standard fork-based worker is run only in the Linux container.
    Worker([QUEUE_NAME], connection=connection(), serializer=JSONSerializer).work()

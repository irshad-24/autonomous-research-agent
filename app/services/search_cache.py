"""Short-lived Redis cache; Redis outages fail open to live search."""
import hashlib
import json
import logging
from app.schemas.evidence import Source
logger=logging.getLogger(__name__)

class CachedSearch:
    def __init__(self, search, redis, ttl=300):
        self.search_service=search
        self.redis=redis
        self.ttl=ttl
    def search(self, query):
        key='research:tavily:v1:'+hashlib.sha256(query.strip().encode()).hexdigest()
        try:
            raw=self.redis.get(key)
            if raw:
                logger.info("Search cache hit")
                return [Source.model_validate(x) for x in json.loads(raw)]
        except Exception:
            logger.warning('Search cache read failed; using live search.')
        sources=self.search_service.search(query)
        if sources:
            try: self.redis.setex(key,self.ttl,json.dumps([s.model_dump(mode='json') for s in sources]))
            except Exception: logger.warning('Search cache write failed.')
        return sources

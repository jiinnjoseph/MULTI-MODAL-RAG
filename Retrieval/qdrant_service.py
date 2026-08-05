from functools import lru_cache
from qdrant_client import QdrantClient
from Utils.secrets import get_secret




@lru_cache(maxsize=1)
def get_client():
    """
    Lazily load Qdrant client once per process.
    """
    url = get_secret("QDRANT_URL")
    api_key = get_secret("QDRANT_API_KEY")
    timeout = 60
    
    return QdrantClient(url=url, api_key=api_key,timeout=timeout)


print(type(get_secret("QDRANT_URL")))
print(type(get_secret("QDRANT_API_KEY")))
print(repr(get_secret("QDRANT_URL")))
print(bool(get_secret("QDRANT_API_KEY")))
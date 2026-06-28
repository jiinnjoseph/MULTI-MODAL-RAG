from functools import lru_cache
from qdrant_client import QdrantClient
from dotenv import load_dotenv
import os

load_dotenv()



@lru_cache(maxsize=1)
def get_client():
    return QdrantClient(
        url=os.getenv("QDRANT_URL"),
    )

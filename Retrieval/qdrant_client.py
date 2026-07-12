from functools import lru_cache
from qdrant_client import QdrantClient
from dotenv import load_dotenv
import os
from Utils.secrets import get_secret

load_dotenv()



@lru_cache(maxsize=1)
def get_client():
    qdrant_url = get_secret("QDRANT_URL") or os.getenv("QDRANT_URL")
    if not qdrant_url:
        raise ValueError(
            "QDRANT_URL is not set. Configure it in your .env file or Streamlit secrets."
        )
    return QdrantClient(
        url=qdrant_url,
        timeout=30,
        check_compatibility=False,
    )

import os
from typing import Optional

from dotenv import load_dotenv
import streamlit as st

load_dotenv()


def get_secret(name: str, default: Optional[str] = None) -> Optional[str]:
    value = os.getenv(name)
    if value and str(value).strip():
        return str(value).strip()

    try:
        secrets = getattr(st, "secrets", None)
        if secrets is None:
            return default

        if hasattr(secrets, "get"):
            candidate = secrets.get(name)
            if candidate is not None and str(candidate).strip():
                return str(candidate).strip()

        if isinstance(secrets, dict) and name in secrets:
            candidate = secrets[name]
            if candidate is not None and str(candidate).strip():
                return str(candidate).strip()
    except Exception:
        pass

    return default


GROQ_API_KEY = get_secret("GROQ_API_KEY")
QDRANT_URL = get_secret("QDRANT_URL")
QDRANT_API_KEY = get_secret("QDRANT_API_KEY")
GEMINI_API_KEY = get_secret("GEMINI_API_KEY")
import os

# Tests must not depend on Ollama or external API keys.
os.environ.setdefault("LLM_PROVIDER", "none")
os.environ.setdefault("ENABLE_DENSE", "false")

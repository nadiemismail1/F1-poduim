"""
Settings. Secrets are read from config.txt (NOT committed, see config.example.txt) or from
environment variables with the same names. Environment variables win.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_FILE = os.environ.get("F1RAG_CONFIG", os.path.join(ROOT, "config.txt"))

DEFAULTS = {
    "NEO4J_URI": "neo4j://localhost:7687",
    "NEO4J_USERNAME": "neo4j",
    "NEO4J_PASSWORD": "",
    "NEO4J_DATABASE": "",          # empty = the server's default database
    "GEMINI_API_KEY": "",
    "GROQ_API_KEY": "",            # optional: Groq-hosted open models (Llama, Qwen, ...)
}


def _read_file(path):
    values = {}
    if not os.path.exists(path):
        return values
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            values[k.strip().upper()] = v.strip()
    return values


def load():
    cfg = dict(DEFAULTS)
    file_values = _read_file(CONFIG_FILE)
    # MS2 config.txt used URI / USERNAME / PASSWORD / DATABASE; accept those names too
    for old, new in [("URI", "NEO4J_URI"), ("USERNAME", "NEO4J_USERNAME"), ("PASSWORD", "NEO4J_PASSWORD"),
                     ("DATABASE", "NEO4J_DATABASE")]:
        if old in file_values and new not in file_values:
            file_values[new] = file_values[old]
    cfg.update({k: v for k, v in file_values.items() if k in DEFAULTS})
    for k in DEFAULTS:
        if os.environ.get(k):
            cfg[k] = os.environ[k]
    return cfg


PATHS = {
    "model": os.path.join(ROOT, "model", "podium_model.joblib"),
    "feature_table": os.path.join(ROOT, "model", "feature_table.csv.gz"),
    "intent_examples_cache": os.path.join(ROOT, "models", "intent_example_embeddings.npz"),
    "logs": os.path.join(ROOT, "logs"),
    "llm_cache": os.path.join(ROOT, "logs", "llm_cache.jsonl"),
}

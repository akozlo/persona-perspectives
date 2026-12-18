"""The paper's model roster, fixed independently of analysis outcomes."""

MODELS = {
    "llama31_8b": {"label": "Llama 3.1 8B", "depth": 32, "block": 24, "family": "Llama"},
    "llama31_70b": {"label": "Llama 3.1 70B", "depth": 80, "block": 60, "family": "Llama"},
    "ministral3_8b": {"label": "Ministral 3 8B", "depth": 34, "block": 26, "family": "Ministral"},
    "ministral3_14b": {"label": "Ministral 3 14B", "depth": 40, "block": 30, "family": "Ministral"},
    "qwen3_8b": {"label": "Qwen 3 8B", "depth": 36, "block": 27, "family": "Qwen"},
    "qwen3_32b": {"label": "Qwen 3 32B", "depth": 64, "block": 48, "family": "Qwen"},
    "gemma3_4b": {"label": "Gemma 3 4B", "depth": 34, "block": 26, "family": "Gemma"},
    "gemma3_27b": {"label": "Gemma 3 27B", "depth": 62, "block": 47, "family": "Gemma"},
}
MAIN_MODEL = "llama31_8b"
REFERENCE_BLOCKS = (4, 8, 12, 16, 20, 24, 28)


def select_models(mode="main", explicit=None):
    if explicit:
        selected = list(dict.fromkeys(explicit))
        unknown = set(selected) - set(MODELS)
        if unknown:
            raise ValueError("Unknown or excluded model(s): " + ", ".join(sorted(unknown)))
        return selected
    if mode == "main":
        return [MAIN_MODEL]
    if mode in ("models", "supplement"):
        return [name for name in MODELS if name != MAIN_MODEL]
    if mode == "all":
        return list(MODELS)
    raise ValueError(f"Unknown mode: {mode}")

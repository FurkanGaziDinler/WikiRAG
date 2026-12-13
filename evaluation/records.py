import json
from pathlib import Path
import pandas as pd


def save_record(path, method, model, settings, metrics_df, **extra):
    """Appends one experiment to Records.json.

    method:   "simple", "advanced", ...
    settings: dict of run settings (question split, pool, k, n, prefix, seed, ...)
    extra:    any additional info to store (reranker, hybrid weight, ...)
    """
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"Records": []}

    data["Records"].append({
        "id": len(data["Records"]) + 1,
        "time": pd.Timestamp.now().isoformat(timespec="seconds"),
        "method": method,
        "model": model,
        "settings": settings,
        "metrics": dict(zip(metrics_df["Metric"], metrics_df["Value"])),
        **extra,
    })

    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
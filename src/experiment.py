"""Orquesta un experimento: config yaml -> data -> modelo -> eval -> log MLflow.

Cada corrida es un yaml en configs/runs/, no un notebook distinto (principio
de diseno, seccion 8.2 del plan). Ablations = generar N yamls con un loop y
correr este mismo script.
"""

from pathlib import Path

import mlflow
import pandas as pd
import yaml

from src.config_final import cargar_datos, crear_modelo

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MLRUNS_DIR = Path(__file__).resolve().parent.parent / "mlruns"
# mlflow>=3 deprecó el backend de filesystem plano (./mlruns) -- usamos sqlite
# local, sigue sin necesitar servidor ni cuenta (plan, seccion 8.2).
MLFLOW_TRACKING_URI = f"sqlite:///{(MLRUNS_DIR / 'mlflow.db').as_posix()}"


def load_config(config_path: str) -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_split(config: dict) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Usa el PROTOCOLO COMUN por defecto (`*_comun.parquet`) -- ver
    src/config_final.py. Un yaml puede pedir `split: validation` para elegir
    hiperparametros, o `comun: false` para reproducir numeros previos al
    2026-09-09."""
    return cargar_datos(
        split=config.get("split", "test"), comun=config.get("comun", True)
    )


def build_model(config: dict):
    """Delega en src/config_final.py, que es la fuente unica de verdad de la
    config de cada modelo. El yaml solo necesita `model` (y opcionalmente
    overrides puntuales para ablations)."""
    reservadas = {"model", "experiment_group", "run_id", "save_model", "split", "comun"}
    overrides = {k: v for k, v in config.items() if k not in reservadas and k != "seed"}
    return crear_modelo(config["model"], seed=config.get("seed", 42), **overrides)


def run_experiment(config_path: str) -> dict:
    from src.evaluation.evaluator import evaluate

    config = load_config(config_path)
    MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config["experiment_group"])

    with mlflow.start_run(run_name=config["run_id"]):
        mlflow.log_params({k: v for k, v in config.items() if not isinstance(v, dict)})
        mlflow.set_tag("model_family", config["model"])

        train, evaluacion, universo_libros = load_split(config)
        model = build_model(config)
        model.fit(train, config)

        # train= excluye del pool de negativos lo que el lector ya leyo y
        # deriva train_libros para la segmentacion cold/warm.
        metrics = evaluate(model, evaluacion, universo_libros, train=train)
        metricas_logueables = {
            k.replace("@", "_at_"): v for k, v in metrics.items() if not k.startswith("_")
        }
        mlflow.log_metrics(metricas_logueables)

        print(f"Run: {config['run_id']}")
        for k, v in metricas_logueables.items():
            print(f"  {k}: {v:.4f}")

        return metrics


if __name__ == "__main__":
    import sys

    run_experiment(sys.argv[1] if len(sys.argv) > 1 else "configs/runs/popularity_v1.yaml")

import os
import tempfile
import time

import pandas as pd
import requests

from app.database import SessionLocal, engine
from app.models import Base, Question, STATUS_CLASIFICADA, STATUS_PENDIENTE

DATASET_URL = (
    "https://huggingface.co/datasets/salsarra/SQAC-Corrected/"
    "resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
)


def download_parquet(url: str, max_retries: int = 5) -> str:
    """
    Descarga el parquet. Si Hugging Face responde 429 (demasiadas
    solicitudes), espera un poco y reintenta en vez de fallar de una.
    """
    for intento in range(1, max_retries + 1):
        print(f"Descargando {url}... (intento {intento}/{max_retries})")
        r = requests.get(url, stream=True)

        if r.status_code == 429:
            espera = 15 * intento  # espera creciente: 15s, 30s, 45s...
            print(f"  Servidor ocupado (429). Esperando {espera}s antes de reintentar...")
            time.sleep(espera)
            continue

        r.raise_for_status()
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".parquet")
        tmp.write(r.content)
        tmp.close()
        return tmp.name

    raise RuntimeError(
        "No se pudo descargar el dataset tras varios intentos (error 429 persistente)."
    )


def classify(raw_category) -> tuple[str | None, str]:
    """
    Intenta clasificar la pregunta con la categoría que trae el dataset.

    - Si la categoría es conocida (no nula, no vacía): se guarda como
      definitiva y el estado queda "clasificada" -> disponible de inmediato.
    - Si es desconocida: NO se bloquea el insert ni se descarta la fila.
      Se guarda category=None y status="pendiente" para que, más adelante,
      un administrador o un re-entrenamiento la complete (consistencia
      eventual).
    """
    if raw_category is not None and str(raw_category).strip() not in ("", "nan", "None"):
        return str(raw_category).strip(), STATUS_CLASIFICADA
    return None, STATUS_PENDIENTE


def load_questions():
    # Crea la tabla si todavía no existe
    Base.metadata.create_all(bind=engine)

    parquet_path = download_parquet(DATASET_URL)
    # ACA ESTA EL CAMBIO: .head(1700) para limitar a 1700 filas exactas
    df = pd.read_parquet(parquet_path).head(1700)
    os.unlink(parquet_path)

    print(f"Columnas disponibles: {list(df.columns)}")
    print(f"Filas a procesar: {len(df)}")
    print(df.head(3))

    session = SessionLocal()
    pendientes = 0
    clasificadas = 0
    try:
        for _, row in df.iterrows():
            # SQAC-Corrected trae: question, context, title, answers (dict con
            # 'text' y 'answer_start'). Extraemos el primer texto de respuesta.
            answers = row.get("answers", None)
            if isinstance(answers, dict) and len(answers.get("text", [])) > 0:
                answer_text = answers["text"][0]
            else:
                answer_text = ""

            # `title` es el tema del artículo de origen (ej. "Historia de Japón"),
            # lo usamos como categoría.
            category, status = classify(row.get("title", None))
            if status == "pendiente":
                pendientes += 1
            else:
                clasificadas += 1

            question = Question(
                question=row.get("question", ""),
                answer=answer_text,
                category=category,
                status=status,
                source="SQAC-Corrected",
            )
            # Cada fila se agrega sin importar si quedó pendiente:
            # nunca se descarta ni se bloquea el resto de la carga.
            session.add(question)

        session.commit()
        print(f"Se insertaron {len(df)} preguntas correctamente.")
        print(f"  -> clasificadas de inmediato: {clasificadas}")
        print(f"  -> pendientes de clasificación: {pendientes}")
    except Exception as e:
        session.rollback()
        print(f"Error: {e}")
    finally:
        session.close()


if __name__ == "__main__":
    load_questions()
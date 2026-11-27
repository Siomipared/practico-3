from transformers import pipeline
from app.database import SessionLocal
from app.models import Question, STATUS_CLASIFICADA, STATUS_PENDIENTE

ETIQUETAS = ["historia", "arte", "entretenimiento", "deporte", "geografía", "ciencia"]
UMBRAL_CONFIANZA = 0.50


def ejecutar_clasificacion_masiva():
    print("Cargando modelo de IA...")
    clasificador = pipeline(
        "zero-shot-classification",
        model="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
    )

    db = SessionLocal()
    try:
        preguntas_a_procesar = db.query(Question).filter(
            ~Question.category.in_(ETIQUETAS)
        ).all()

        total = len(preguntas_a_procesar)
        print(f"Se encontraron {total} preguntas para re-clasificar.")

        for i, p in enumerate(preguntas_a_procesar, 1):
            resultado = clasificador(p.question, ETIQUETAS, multi_label=False)
            mejor_categoria = resultado["labels"][0]
            confianza = resultado["scores"][0]

            p.confidence = confianza

            if confianza >= UMBRAL_CONFIANZA:
                p.category = mejor_categoria
                p.status = STATUS_CLASIFICADA
            else:
                p.category = None
                p.status = STATUS_PENDIENTE

            if i % 50 == 0 or i == total:
                print(f"Progreso: {i}/{total} procesadas...")
                db.commit()

        db.commit()
        print("\nProceso finalizado.")

    except Exception as e:
        db.rollback()
        print(f"Error durante el procesamiento: {e}")
    finally:
        db.close()


if __name__ == "__main__":
    ejecutar_clasificacion_masiva()
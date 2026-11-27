json-server is now active!ipeline
from app.database import SessionLocal
from app.models import Question, STATUS_CLASIFICADA, STATUS_PENDIENTE

def ejecutar_clasificacion_masiva():
    print("Cargando modelo de IA...")
    clasificador = pipeline(
        "zero-shot-classification",
        model="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli" 
    )
    
    etiquetas = ["arte", "entretenimiento", "geografía", "historia", "deporte", "ciencia"]
    UMBRAL_CONFIANZA = 0.50 

    db = SessionLocal()
    try:
        # Filtramos para procesar TODAS las preguntas que NO tengan ya una de las 6 etiquetas correctas
        preguntas_a_procesar = db.query(Question).filter(
            ~Question.category.in_(etiquetas)
        ).all()
        
        total = len(preguntas_a_procesar)
        print(f"Se encontraron {total} preguntas para re-clasificar.")
        print("⏳ ADVERTENCIA: Procesar 15.000 preguntas tomará bastante tiempo...")

        for i, p in enumerate(preguntas_a_procesar, 1):
            resultado = clasificador(p.question, etiquetas, multi_label=False)
            mejor_categoria = resultado['labels'][0]
            confianza = resultado['scores'][0]

            if confianza >= UMBRAL_CONFIANZA:
                p.category = mejor_categoria
                p.status = STATUS_CLASIFICADA
            else:
                p.category = None
                p.status = STATUS_PENDIENTE
            
            # Imprimir y guardar progreso cada 50 preguntas
            if i % 50 == 0 or i == total:
                print(f"Progreso: {i}/{total} procesadas...")
                db.commit() # Guardamos en lotes por si se interrumpe el proceso

        db.commit()
        print("\nProceso finalizado. Base de datos actualizada con las nuevas categorías.")

    except Exception as e:
        db.rollback()
        print(f"Error durante el procesamiento: {e}")
    finally:
        db.close()

if __name__ == "__main__":
    ejecutar_clasificacion_masiva()
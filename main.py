import random
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.database import engine, get_db
from app.models import Base, Question, STATUS_CLASIFICADA, STATUS_PENDIENTE
from app.config import ETIQUETAS, MODELO_IA

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Se ejecuta al arrancar la API: crea las tablas si no existen
    Base.metadata.create_all(bind=engine)
    yield


# ==========================================
# Configuración visual para Swagger (Portada)
# ==========================================
descripcion_api = """
Motor de clasificación inteligente para evaluación de datos.

### Características principales:
* **Persistencia:** Base de datos relacional SQLite.
* **Motor NLP:** Clasificación Zero-Shot mediante Hugging Face.
* **Validación:** Reglas estrictas de integridad de datos con Pydantic.
"""

app = FastAPI(
    title="API de Clasificación con Inteligencia Artificial", 
    description=descripcion_api, 
    version="1.0.0", 
    lifespan=lifespan
)


# ==========================================
# Modelos Pydantic (con ejemplos visuales)
# ==========================================

class ClassifyPayload(BaseModel):
    category: Literal["historia", "arte", "entretenimiento", "deporte", "geografia", "ciencia"]
    
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "category": "historia"
                }
            ]
        }
    }

class QuestionCreate(BaseModel):
    question: str = Field(..., min_length=1)
    answer: str
    category: str | None = None
    source: str | None = None

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "question": "¿En qué año se fundó la primera universidad de Argentina?",
                    "answer": "1613",
                    "category": "historia",
                    "source": "Manual de Historia"
                }
            ]
        }
    }


# ==========================================
# Endpoints Generales (Catálogo)
# ==========================================

@app.get("/", tags=["Inicio"])
def root():
    return {
        "message": "Questions API funcionando",
        "endpoints": ["/questions", "/questions/{id}", "/stats"],
    }


@app.get("/questions", tags=["Catálogo de Preguntas"])
def list_questions(skip: int = 0, limit: int = 10, db: Session = Depends(get_db)):
    questions = db.query(Question).offset(skip).limit(limit).all()
    return questions


@app.get("/questions/{question_id}", tags=["Catálogo de Preguntas"])
def get_question(question_id: int, db: Session = Depends(get_db)):
    question = db.query(Question).filter(Question.id == question_id).first()
    if not question:
        raise HTTPException(status_code=404, detail="Pregunta no encontrada")
    return question


@app.post("/questions", tags=["Catálogo de Preguntas"])
def create_question(payload: QuestionCreate, db: Session = Depends(get_db)):
    """
    Crea una nueva pregunta determinando automáticamente su estado.
    """
    estado_asignado = STATUS_CLASIFICADA if payload.category else STATUS_PENDIENTE

    nueva_pregunta = Question(
        question=payload.question,
        answer=payload.answer,
        category=payload.category,
        source=payload.source,
        status=estado_asignado
    )
    
    db.add(nueva_pregunta)
    db.commit()
    db.refresh(nueva_pregunta)
    
    return nueva_pregunta


@app.get("/stats", tags=["Estadísticas"])
def get_stats(db: Session = Depends(get_db)):
    """
    Devuelve la cantidad total de preguntas y la distribución por categoría.
    """
    total_preguntas = db.query(Question).count()
    
    conteo_categorias = db.query(
        Question.category, 
        func.count(Question.id)
    ).group_by(Question.category).all()
    
    distribucion = {
        (categoria if categoria else "Sin categoría"): cantidad 
        for categoria, cantidad in conteo_categorias
    }
    
    return {
        "total_preguntas": total_preguntas,
        "distribucion_por_categoria": distribucion
    }


@app.get("/questions/category/{category}", tags=["Catálogo de Preguntas"])
def get_questions_by_category(
    category: str, skip: int = 0, limit: int = 10, db: Session = Depends(get_db)
):
    questions = (
        db.query(Question)
        .filter(func.lower(Question.category) == category.lower())
        .offset(skip)
        .limit(limit)
        .all()
    )
    if not questions:
        raise HTTPException(status_code=404, detail=f"No se encontraron preguntas para la categoría '{category}'")
    return questions


@app.get("/questions/status/pending", tags=["Clasificación Automática (IA)"])
def list_pending_questions(skip: int = 0, limit: int = 10, db: Session = Depends(get_db)):
    """
    Muestra preguntas que ingresaron sin categoría y están esperando clasificación.
    """
    questions = (
        db.query(Question)
        .filter(Question.status == STATUS_PENDIENTE)
        .offset(skip)
        .limit(limit)
        .all()
    )
    return questions


# ==========================================
# Clasificación con IA REAL
# ==========================================

_clasificador_cache = {"pipeline": None}

def _obtener_clasificador():
    if _clasificador_cache["pipeline"] is None:
        from transformers import pipeline
        _clasificador_cache["pipeline"] = pipeline(
            "zero-shot-classification",
            model=MODELO_IA,
        )
    return _clasificador_cache["pipeline"]


@app.get("/questions/status/pending/confidence", tags=["Clasificación Automática (IA)"])
def list_pending_questions_with_confidence(limit: int = 2, db: Session = Depends(get_db)):
    """
    Evalúa las preguntas pendientes usando el modelo Zero-Shot de Hugging Face.
    Límite configurado en 2 para garantizar tiempos de respuesta rápidos en la demostración.
    """
    pendientes = (
        db.query(Question)
        .filter(Question.status == STATUS_PENDIENTE)
        .limit(limit)
        .all()
    )

    clasificador = _obtener_clasificador()
    resultado = []

    for p in pendientes:
        prediccion = clasificador(p.question, ETIQUETAS, multi_label=False)
        desglose = [
            {"categoria": label, "porcentaje": round(score * 100, 1)}
            for label, score in zip(prediccion["labels"], prediccion["scores"])
        ]
        desglose.sort(key=lambda x: x["porcentaje"], reverse=True)

        confidence_original = getattr(p, 'confidence', None)

        resultado.append({
            "id": p.id,
            "question": p.question,
            "answer": p.answer,
            "confidence_original": confidence_original,
            "desglose_categorias": desglose,
        })

    return resultado


@app.patch("/questions/{question_id}/classify", tags=["Clasificación Automática (IA)"])
def classify_question(
    question_id: int, payload: ClassifyPayload, db: Session = Depends(get_db)
):
    """
    Guarda la categoría seleccionada y actualiza el estado de la pregunta.
    Validado estrictamente por Pydantic para evitar errores de tipeo.
    """
    question = db.query(Question).filter(Question.id == question_id).first()
    if not question:
        raise HTTPException(status_code=404, detail="Pregunta no encontrada")

    question.category = payload.category
    question.status = STATUS_CLASIFICADA
    
    if hasattr(question, 'classified_at'):
        question.classified_at = datetime.now(timezone.utc)
        
    db.commit()
    db.refresh(question)
    return question
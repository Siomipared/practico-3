import sys
from app.database import SessionLocal
from app.models import Question, STATUS_CLASIFICADA, STATUS_PENDIENTE

# Mapeo numérico -> categoría, para clasificar rápido escribiendo solo un dígito.
CATEGORIAS_POR_NUMERO = {
    "1": "historia",
    "2": "arte",
    "3": "entretenimiento",
    "4": "deporte",
    "5": "geografía",
    "6": "ciencia",
}

ETIQUETAS = list(CATEGORIAS_POR_NUMERO.values())


def listar_pendientes(db):
    """Devuelve las preguntas pendientes ordenadas por confianza (las más
    dudosas -confianza más baja- primero, para priorizar revisión)."""
    return (
        db.query(Question)
        .filter(Question.status == STATUS_PENDIENTE)
        .order_by(Question.confidence.asc().nullsfirst())
        .all()
    )


def mostrar_tabla(pendientes):
    if not pendientes:
        print("No hay preguntas pendientes.")
        return

    print(f"\n{'ID':<5} {'Confianza':<10} {'Pregunta'}")
    print("-" * 80)
    for p in pendientes:
        confianza_str = f"{p.confidence:.2f}" if p.confidence is not None else "N/A"
        pregunta_corta = (p.question[:60] + "...") if len(p.question) > 60 else p.question
        print(f"{p.id:<5} {confianza_str:<10} {pregunta_corta}")
    print("-" * 80)
    print(f"Total pendientes: {len(pendientes)}\n")


def mostrar_desglose_categorias(clasificador, pregunta_texto):
    """Corre el modelo sobre la pregunta y muestra el % de las 6 categorías,
    ordenadas de mayor a menor, junto al número que hay que escribir para
    elegir cada una."""
    resultado = clasificador(pregunta_texto, ETIQUETAS, multi_label=False)

    # Mapeamos nombre de categoría -> número, para mostrar el número junto al %.
    nombre_a_numero = {v: k for k, v in CATEGORIAS_POR_NUMERO.items()}

    pares = list(zip(resultado["labels"], resultado["scores"]))
    pares.sort(key=lambda x: x[1], reverse=True)  # de mayor a menor porcentaje

    print("Porcentaje del modelo por categoría:")
    for nombre, score in pares:
        numero = nombre_a_numero[nombre]
        print(f"  {numero} - {nombre:<18} {score * 100:5.1f}%")


def clasificar_manual(db, pendientes, clasificador):
    """Recorre cada pendiente, muestra el desglose de las 6 categorías y le
    pide al usuario que asigne categoría escribiendo el número correspondiente."""
    for p in pendientes:
        confianza_str = f"{p.confidence:.2f}" if p.confidence is not None else "N/A"
        print("\n" + "=" * 80)
        print(f"ID: {p.id} | Mejor confianza registrada: {confianza_str}")
        print(f"Pregunta: {p.question}")
        print(f"Respuesta: {p.answer}")

        mostrar_desglose_categorias(clasificador, p.question)

        entrada = input(
            "Elegí un número (o 's' para saltar, 'q' para salir): "
        ).strip().lower()

        if entrada == "q":
            print("Saliendo sin procesar el resto.")
            break
        if entrada == "s" or entrada == "":
            continue
        if entrada not in CATEGORIAS_POR_NUMERO:
            print(f"'{entrada}' no es una opción válida (1-6). Se salteó esta pregunta.")
            continue

        categoria_elegida = CATEGORIAS_POR_NUMERO[entrada]
        p.category = categoria_elegida
        p.status = STATUS_CLASIFICADA
        db.commit()
        print(f"Pregunta {p.id} clasificada como '{categoria_elegida}'.")


def main():
    modo_manual = "--manual" in sys.argv

    db = SessionLocal()
    try:
        pendientes = listar_pendientes(db)
        mostrar_tabla(pendientes)

        if modo_manual and pendientes:
            # Solo cargamos el modelo de IA si realmente vamos a clasificar,
            # porque cargarlo tarda unos segundos y consume memoria.
            print("Cargando modelo de IA para calcular el desglose por categoría...")
            from transformers import pipeline
            clasificador = pipeline(
                "zero-shot-classification",
                model="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
            )
            clasificar_manual(db, pendientes, clasificador)
    finally:
        db.close()


if __name__ == "__main__":
    main()

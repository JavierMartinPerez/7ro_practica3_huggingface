import time
import gradio as gr
from transformers import pipeline

MODELO_CLASIFICACION = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
MODELO_SENTIMIENTO = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"
MODELO_GENERACION = "Qwen/Qwen2.5-0.5B-Instruct"

AREAS_MUNICIPALES = [
    "Urbanismo y vía pública",
    "Limpieza y residuos",
    "Cultura y fiestas",
    "Seguridad y convivencia",
    "Atención ciudadana",
]

classifier = pipeline(
    task="zero-shot-classification",
    model=MODELO_CLASIFICACION,
)

sentiment_analyzer = pipeline(
    task="sentiment-analysis",
    model=MODELO_SENTIMIENTO,
)

generator = pipeline(
    task="text-generation",
    model=MODELO_GENERACION,
)

def _generar_con_instruccion(system_prompt: str, texto: str, max_tokens: int = 200) -> str:
    mensajes = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": texto},
    ]
    salida = generator(mensajes, max_new_tokens=max_tokens, do_sample=False)
    generado = salida[0]["generated_text"]
    if isinstance(generado, list) and generado:
        return generado[-1]["content"].strip()
    return str(generado).strip()

def clasificar_texto(texto: str):
    if not texto or not texto.strip():
        return "", ""
    inicio = time.perf_counter()
    res = classifier(texto, candidate_labels=AREAS_MUNICIPALES)
    duracion = time.perf_counter() - inicio
    etiqueta = res["labels"][0]
    puntuacion = float(res["scores"][0])
    return f"{etiqueta} ({puntuacion:.1%})", f"{duracion:.2f} s"

def analizar_sentimiento(texto: str):
    if not texto or not texto.strip():
        return "", ""
    inicio = time.perf_counter()
    res = sentiment_analyzer(texto)[0]
    duracion = time.perf_counter() - inicio
    etiqueta = res["label"].upper()
    puntuacion = float(res["score"])
    return f"{etiqueta} ({puntuacion:.1%})", f"{duracion:.2f} s"

def resumir_texto(texto: str):
    if not texto or not texto.strip():
        return "", ""
    inicio = time.perf_counter()
    resumen = _generar_con_instruccion(
        "Resume el siguiente texto en español de forma clara y breve, manteniendo los datos clave.",
        texto,
        max_tokens=180,
    )
    duracion = time.perf_counter() - inicio
    return resumen, f"{duracion:.2f} s"

def traducir_texto(texto: str):
    if not texto or not texto.strip():
        return "", ""
    inicio = time.perf_counter()
    traduccion = _generar_con_instruccion(
        "Translate the user's text from Spanish to English. Return only the English translation.",
        texto,
        max_tokens=200,
    )
    duracion = time.perf_counter() - inicio
    return traduccion, f"{duracion:.2f} s"

TAREAS = [
    ("Análisis de sentimientos", analizar_sentimiento, "Escribe un comentario o queja de un vecino..."),
    ("Resumen de texto", resumir_texto, "Pega aquí un bando, acta o texto largo para resumir..."),
    ("Traducción", traducir_texto, "Escribe aquí el texto en español a traducir al inglés..."),
    ("Clasificación de texto", clasificar_texto, "Escribe una sugerencia o incidencia vecinal..."),
]

with gr.Blocks(title="Ayuntamiento de Monzalbarba — Portal IA") as demo:
    gr.Markdown("# Ayuntamiento de Monzalbarba — Asistente Municipal")

    with gr.Tabs():
        for nombre_pestana, funcion_tarea, placeholder_txt in TAREAS:
            with gr.Tab(nombre_pestana):
                entrada_texto = gr.Textbox(
                    label="Texto de entrada",
                    lines=4,
                    placeholder=placeholder_txt,
                )
                boton_ejecutar = gr.Button("Ejecutar")

                with gr.Row():
                    salida_resultado = gr.Textbox(
                        label="Resultado", lines=4, interactive=False
                    )
                    salida_tiempo = gr.Textbox(
                        label="Tiempo de ejecución", interactive=False
                    )

                boton_ejecutar.click(
                    fn=funcion_tarea,
                    inputs=[entrada_texto],
                    outputs=[salida_resultado, salida_tiempo],
                )

if __name__ == "__main__":
    demo.launch()
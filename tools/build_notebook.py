"""Genera notebook/extraccion_entidades_json.ipynb a partir de los .py del repo.

Las celdas 2-4 del notebook son `%%writefile` con el contenido literal de prepare_data.py,
train.py y eval.py. Generarlas en lugar de mantenerlas a mano evita el problema clasico de
este tipo de proyecto: que el notebook y los scripts dejen de coincidir en silencio.

    python tools/build_notebook.py            # (re)genera el notebook
    python tools/build_notebook.py --check    # falla si el notebook esta desactualizado
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DESTINO = os.path.join(RAIZ, "notebook", "extraccion_entidades_json.ipynb")
ADAPTADOR = "out/qwen3-0.6b-entidades-es-lora"


def leer(nombre: str) -> str:
    with io.open(os.path.join(RAIZ, nombre), encoding="utf-8") as fh:
        return fh.read().rstrip("\n")


def md(texto: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": texto.strip("\n").splitlines(keepends=True)}


def code(texto: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": texto.strip("\n").splitlines(keepends=True)}


def escribir_script(nombre: str) -> dict:
    return code(f"%%writefile {nombre}\n{leer(nombre)}")


CELDA_10 = '''
import json

from eval import a_conjunto  # el mismo comparador que usa la evaluacion, no otro distinto

base = json.load(open("results/base.json", encoding="utf-8"))
ajustado = json.load(open("results/ajustado.json", encoding="utf-8"))
pares = list(zip(base["ejemplos"], ajustado["ejemplos"]))

# 1) El impuesto de formato: casos donde el base NO devuelve JSON y el ajustado SI.
arreglados = [(b, a) for b, a in pares if not b["estricto"] and a["estricto"]]
print(f"{len(arreglados)} de {len(pares)} casos pasan de 'no es JSON' a 'JSON valido'\\n")
for b, a in arreglados[:5]:
    print("TEXTO    :", b["texto"][:140])
    print("BASE     :", repr(b["salida_cruda"][:240]))
    print("AJUSTADO :", repr(a["salida_cruda"][:240]))
    print("ORO      :", json.dumps(b["oro"], ensure_ascii=False))
    print("-" * 100)

# 2) Errores de contenido: el ajustado respeta el esquema pero se equivoca de entidades.
print("\\n=== el formato esta bien pero el contenido no ===\\n")
mostrados = 0
for _, a in pares:
    if mostrados >= 5 or not a["esquema_ok"] or a_conjunto(a["pred"]) == a_conjunto(a["oro"]):
        continue
    print("TEXTO :", a["texto"][:140])
    print("ORO   :", json.dumps(a["oro"], ensure_ascii=False))
    print("PRED  :", json.dumps(a["pred"], ensure_ascii=False))
    print("-" * 100)
    mostrados += 1

# 3) Lo que sigue sin cumplir el esquema despues del ajuste.
rotos = [a for _, a in pares if not a["esquema_ok"]]
print(f"\\n=== {len(rotos)} salidas siguen sin cumplir el esquema tras el ajuste ===\\n")
for a in rotos[:5]:
    print("TEXTO :", a["texto"][:140])
    print("SALIDA:", repr(a["salida_cruda"][:240]))
    print("-" * 100)
'''

CELDA_11 = f'''
# Necesitas un token con permiso de ESCRITURA: huggingface.co/settings/tokens
REPO_HF = "tu-usuario/qwen3-0.6b-entidades-es-lora"   # <-- cambialo por el tuyo

from huggingface_hub import HfApi, notebook_login

notebook_login()

api = HfApi()
api.create_repo(REPO_HF, exist_ok=True)
api.upload_folder(folder_path="{ADAPTADOR}", repo_id=REPO_HF)
print("subido a https://huggingface.co/" + REPO_HF)
'''

CELDA_12 = f'''
import os
import shutil

os.makedirs("entrega", exist_ok=True)
shutil.copytree("{ADAPTADOR}", "entrega/adaptador", dirs_exist_ok=True)
shutil.copytree("results", "entrega/results", dirs_exist_ok=True)
shutil.make_archive("entrega", "zip", "entrega")

# De entrega/results salen los ficheros que van al repo de GitHub (results/*.json y tabla.md).
try:
    from google.colab import files
    files.download("entrega.zip")
except ImportError:
    print("fuera de Colab: el zip esta en entrega.zip")
'''


def construir() -> dict:
    celdas = [
        md("""
# Extraccion de entidades a JSON (espanol)

Ajuste fino de `Qwen/Qwen3-0.6B` con LoRA para que devuelva **JSON valido y conforme a un
esquema fijo** al extraer personas, organizaciones y lugares de un texto en espanol.

Entrenado y medido en una **T4 gratuita de Colab**. Ejecuta las celdas en orden.
Las celdas 2-4 estan generadas desde los scripts del repo con `tools/build_notebook.py`.
"""),
        md("## CELDA 1 — Comprobar GPU e instalar\n\nSi `nvidia-smi` no imprime una T4 (o similar), no tienes GPU asignada: *Entorno de ejecucion > Cambiar tipo de entorno de ejecucion > T4 GPU*. Para y cambialo antes de seguir."),
        code("""
!nvidia-smi

# torch viene ya instalado en Colab con CUDA: NO lo reinstales, romperia la GPU.
!pip -q install -U "transformers>=4.51,<5" "peft>=0.14" "datasets>=2.19" "accelerate>=0.34" "huggingface_hub>=0.26"

# Si pip pide reiniciar el entorno de ejecucion, reinicialo y vuelve a ejecutar SOLO esta celda.
"""),
        md("## CELDA 2 — `prepare_data.py`\n\nDefine la tarea (esquema, prompt, parseo) y construye los splits. `train.py` y `eval.py` importan el prompt de aqui, para que no haya dos copias que puedan divergir."),
        escribir_script("prepare_data.py"),
        md("## CELDA 3 — `train.py`"),
        escribir_script("train.py"),
        md("## CELDA 4 — `eval.py`"),
        escribir_script("eval.py"),
        md("## CELDA 5 — Construir el dataset\n\nDebe imprimir tres lineas con los recuentos (test / val / train). La primera vez tarda un par de minutos porque descarga WikiNEuRal."),
        code("!python prepare_data.py"),
        md("## CELDA 6 — Evaluar el modelo BASE\n\nEste es el punto de partida, antes de entrenar. Va a salir malo: eso es exactamente lo que queremos medir."),
        code("!python eval.py --label base --out results/base.json"),
        md("## CELDA 7 — Entrenar\n\n20-30 minutos en una T4. Si da `CUDA out of memory`, relanzalo con la segunda linea (comentada)."),
        code("""
!python train.py

# Si se queda sin memoria:
# !python train.py --batch 1 --grad-accum 16 --max-len 512 --gradient-checkpointing
"""),
        md("## CELDA 8 — Evaluar el modelo AJUSTADO"),
        code(f'!python eval.py --adapter {ADAPTADOR} --label ajustado --out results/ajustado.json'),
        md("## CELDA 9 — La tabla para el README\n\nEstos son los numeros que van al README. Tambien se guardan en `results/tabla.md`."),
        code("!python eval.py --tabla results/base.json results/ajustado.json"),
        md("## CELDA 10 — Mirar los fallos\n\nEsta es la celda que te permite *explicar* el resultado, y no solo ensenar un numero. Aqui ves con tus ojos por que falla el base: si es **formato** (prosa o vallas de codigo antes del JSON) o si es **contenido** (JSON impecable con las listas vacias). No des por supuesto cual de los dos: miralo."),
        code(CELDA_10),
        md("## CELDA 11 — Subir los pesos a Hugging Face (opcional, recomendado)\n\nNecesitas un token con permiso de escritura de [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)."),
        code(CELDA_11),
        md("## CELDA 12 — Descargar para el repo\n\nBaja el adaptador y los resultados. Los ficheros de `results/` son los que se commitean en GitHub."),
        code(CELDA_12),
    ]

    return {
        "cells": celdas,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true", help="no escribe: falla si el notebook esta desactualizado")
    args = p.parse_args()

    nuevo = json.dumps(construir(), ensure_ascii=False, indent=1) + "\n"

    if args.check:
        if not os.path.exists(DESTINO):
            sys.exit(f"falta {DESTINO}: ejecuta python tools/build_notebook.py")
        actual = io.open(DESTINO, encoding="utf-8").read()
        if actual != nuevo:
            sys.exit("el notebook esta desactualizado respecto a los .py: "
                     "ejecuta python tools/build_notebook.py")
        print("notebook al dia")
        return

    os.makedirs(os.path.dirname(DESTINO), exist_ok=True)
    with io.open(DESTINO, "w", encoding="utf-8") as fh:
        fh.write(nuevo)
    n_codigo = sum(c["cell_type"] == "code" for c in construir()["cells"])
    print(f"escrito {os.path.relpath(DESTINO, RAIZ)}  ({n_codigo} celdas de codigo)")


if __name__ == "__main__":
    main()

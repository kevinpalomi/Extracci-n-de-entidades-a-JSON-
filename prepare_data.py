"""Extraccion de entidades a JSON (espanol): definicion de la tarea y construccion del dataset.

Este modulo hace dos cosas a proposito:

  1. Define LA TAREA: el esquema JSON, el prompt y como se serializa la respuesta.
  2. Construye los splits a partir de ``Babelscape/wikineural`` (``train_es`` / ``val_es`` / ``test_es``).

``train.py`` y ``eval.py`` importan (1) de aqui. Si el prompt estuviera copiado en dos
sitios, editar uno solo introduciria un sesgo train/eval silencioso: el modelo se
entrenaria con un formato y se mediria con otro. Una sola definicion lo hace imposible.

Uso:
    python prepare_data.py --out data
"""

from __future__ import annotations

import argparse
import json
import os
import random
import unicodedata

# --- Esquema de la tarea ---------------------------------------------------

# WikiNEuRal guarda ner_tags como enteros, sin nombres de clase en los metadatos del
# dataset, asi que el mapeo va fijo aqui. Es el orden estandar IOB2 del dataset y esta
# verificado contra filas reales (GLAAD/UEFA -> ORG, Francia/Dresde -> LOC, etc.).
ETIQUETAS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"]

# MISC se descarta a proposito: en WikiNEuRal cubre nacionalidades, obras y personajes de
# ficcion a la vez (p. ej. "Ratchet" y "Clank" van etiquetados MISC), asi que no es un
# tipo que un esquema pueda definir sin ambiguedad. Quedan tres tipos limpios.
TIPO_A_CLAVE = {"PER": "personas", "ORG": "organizaciones", "LOC": "lugares"}
CLAVES = ["personas", "organizaciones", "lugares"]

SISTEMA = (
    "Eres un extractor de entidades. Dado un texto en español, devuelves EXCLUSIVAMENTE un "
    "objeto JSON con estas tres claves, siempre las tres y en este orden: "
    '"personas", "organizaciones", "lugares". '
    "El valor de cada clave es una lista de cadenas copiadas literalmente del texto, sin "
    "repeticiones y en su orden de aparición. Si no hay entidades de un tipo, pon una lista "
    "vacía. No añadas explicaciones, comentarios ni vallas de código."
)

PLANTILLA_USUARIO = "Texto:\n{texto}\n\nJSON:"


def construir_mensajes(texto: str) -> list[dict]:
    return [
        {"role": "system", "content": SISTEMA},
        {"role": "user", "content": PLANTILLA_USUARIO.format(texto=texto)},
    ]


def construir_prompt(tok, texto: str) -> str:
    """Prompt completo listo para generar, con la plantilla de chat del modelo.

    ``enable_thinking=False`` desactiva el modo razonamiento de Qwen3 (la plantilla
    inserta un bloque <think> vacio). Se usa igual en entrenamiento y en evaluacion, y
    tambien para el modelo base, para que la comparacion sea justa. En modelos cuya
    plantilla ignora ese parametro simplemente no tiene efecto.
    """
    return tok.apply_chat_template(
        construir_mensajes(texto),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def a_json(entidades: dict) -> str:
    """Serializa la respuesta objetivo: tres claves, orden fijo, acentos literales."""
    return json.dumps({k: list(entidades.get(k, [])) for k in CLAVES}, ensure_ascii=False)


def normalizar_superficie(s: str) -> str:
    """Normaliza una entidad para comparar predichas con las de referencia.

    Colapsa espacios y pasa a minusculas (NFKC + casefold). Deliberadamente generoso: no
    queremos medir si el modelo respeta las mayusculas, sino si encuentra la entidad.
    """
    s = unicodedata.normalize("NFKC", s)
    return " ".join(s.split()).casefold()


# --- Detokenizacion --------------------------------------------------------

_SIN_ESPACIO_ANTES = set(".,;:!?)]}%") | {"»", "'", "''"}
_SIN_ESPACIO_DESPUES = set("([{") | {"¡", "¿", "«"}


def detok(tokens: list[str]) -> str:
    """Une tokens en texto pegando la puntuacion.

    La decision de poner espacio depende solo del token actual y del anterior, por lo que
    ``detok(span)`` siempre es una subcadena de ``detok(frase)``. Esa propiedad es la que
    hace que la tarea este bien planteada: toda entidad aparece literalmente en el texto.
    """
    if not tokens:
        return ""
    partes = [tokens[0]]
    for prev, cur in zip(tokens, tokens[1:]):
        if cur in _SIN_ESPACIO_ANTES or prev in _SIN_ESPACIO_DESPUES:
            partes.append(cur)
        else:
            partes.append(" " + cur)
    return "".join(partes)


def extraer_spans(tags: list[int]) -> list[tuple[str, int, int]]:
    """Spans (tipo, inicio, fin) a partir de etiquetas IOB2. Tolera I- sin B- previo."""
    spans: list[tuple[str, int, int]] = []
    i, n = 0, len(tags)
    while i < n:
        et = ETIQUETAS[tags[i]] if 0 <= tags[i] < len(ETIQUETAS) else "O"
        if et == "O":
            i += 1
            continue
        tipo = et[2:]
        j = i + 1
        while j < n and 0 <= tags[j] < len(ETIQUETAS) and ETIQUETAS[tags[j]] == "I-" + tipo:
            j += 1
        spans.append((tipo, i, j))
        i = j
    return spans


def construir_registro(tokens: list[str], tags: list[int]) -> tuple[str, dict, int]:
    """Devuelve (texto, entidades, n_descartadas_misc)."""
    texto = detok(tokens)
    entidades: dict[str, list[str]] = {k: [] for k in CLAVES}
    n_misc = 0
    for tipo, i, j in extraer_spans(tags):
        clave = TIPO_A_CLAVE.get(tipo)
        if clave is None:
            n_misc += 1
            continue
        superficie = detok(tokens[i:j])
        if superficie and superficie not in entidades[clave]:
            entidades[clave].append(superficie)
    return texto, entidades, n_misc


# --- Construccion del dataset ---------------------------------------------

def _elegir(filas, objetivo, frac_vacias, min_tok, max_tok, vistos, rng):
    """Selecciona ``objetivo`` ejemplos, con como mucho ``frac_vacias`` sin entidades."""
    indices = list(range(len(filas)))
    rng.shuffle(indices)

    max_vacias = int(round(objetivo * frac_vacias))
    elegidos, n_vacias = [], 0
    desc = {"longitud": 0, "duplicado": 0, "no_subcadena": 0, "cuota_vacias": 0}

    for idx in indices:
        if len(elegidos) >= objetivo:
            break
        fila = filas[idx]
        tokens, tags = list(fila["tokens"]), list(fila["ner_tags"])
        if not (min_tok <= len(tokens) <= max_tok):
            desc["longitud"] += 1
            continue

        texto, entidades, _ = construir_registro(tokens, tags)
        clave_dedup = " ".join(texto.split()).casefold()
        if not texto or clave_dedup in vistos:
            desc["duplicado"] += 1
            continue

        # Red de seguridad: toda entidad tiene que estar literalmente en el texto.
        if any(s not in texto for k in CLAVES for s in entidades[k]):
            desc["no_subcadena"] += 1
            continue

        vacia = not any(entidades[k] for k in CLAVES)
        if vacia:
            if n_vacias >= max_vacias:
                desc["cuota_vacias"] += 1
                continue
            n_vacias += 1

        vistos.add(clave_dedup)
        elegidos.append({"texto": texto, "entidades": entidades, "objetivo": a_json(entidades)})

    return elegidos, n_vacias, desc


def main() -> None:
    p = argparse.ArgumentParser(description="Construye los splits de extraccion de entidades a JSON.")
    p.add_argument("--out", default="data")
    p.add_argument("--dataset", default="Babelscape/wikineural")
    p.add_argument("--lang", default="es", help="sufijo de split de WikiNEuRal: es, en, it, ...")
    p.add_argument("--train-size", type=int, default=4000)
    p.add_argument("--val-size", type=int, default=200)
    p.add_argument("--test-size", type=int, default=300)
    p.add_argument("--min-tokens", type=int, default=6)
    p.add_argument("--max-tokens", type=int, default=60)
    p.add_argument("--empty-frac", type=float, default=0.10,
                   help="fraccion maxima de ejemplos sin ninguna entidad")
    p.add_argument("--seed", type=int, default=13)
    args = p.parse_args()

    from datasets import load_dataset  # import perezoso: train.py/eval.py no necesitan datasets

    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)
    vistos: set[str] = set()

    # test primero, luego val, luego train: si hubiera frases repetidas entre los splits
    # oficiales, el duplicado se pierde en train y nunca en test. Asi el test queda limpio.
    plan = [("test", f"test_{args.lang}", args.test_size),
            ("val", f"val_{args.lang}", args.val_size),
            ("train", f"train_{args.lang}", args.train_size)]

    resumen = []
    for nombre, split_hf, objetivo in plan:
        print(f"[{nombre}] cargando {args.dataset}:{split_hf} ...", flush=True)
        filas = load_dataset(args.dataset, split=split_hf)
        elegidos, n_vacias, desc = _elegir(
            filas, objetivo, args.empty_frac, args.min_tokens, args.max_tokens, vistos, rng)

        ruta = os.path.join(args.out, f"{nombre}.jsonl")
        with open(ruta, "w", encoding="utf-8") as fh:
            for r in elegidos:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

        n_ent = sum(len(r["entidades"][k]) for r in elegidos for k in CLAVES)
        resumen.append((nombre, ruta, len(elegidos), objetivo, n_vacias, n_ent))
        print(f"  descartados -> {desc}", flush=True)

    print()
    for nombre, ruta, n, objetivo, n_vacias, n_ent in resumen:
        aviso = "" if n == objetivo else f"  (!! pedidos {objetivo})"
        print(f"{nombre:<5} {n:>5} ejemplos  {n_ent:>5} entidades  "
              f"{n_vacias:>3} sin entidades  -> {ruta}{aviso}")


if __name__ == "__main__":
    main()

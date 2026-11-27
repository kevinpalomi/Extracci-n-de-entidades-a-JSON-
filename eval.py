"""Evaluación de extracción de entidades a JSON: modelo base frente a modelo ajustado.

Mide tres cosas distintas a propósito, porque un modelo pequeño sin ajustar suele fallar
por formato antes que por contenido:

  * ``json_valido_estricto``  — la salida, tal cual, ya es JSON. Es lo que necesita quien
    llama a esto desde código: ``json.loads(salida)`` sin tocar nada.
  * ``json_valido_tolerante`` — es JSON después de quitar vallas de código y texto alrededor.
    La diferencia entre estricto y tolerante es exactamente el "impuesto de formato".
  * ``micro_f1``              — F1 sobre las entidades encontradas, con el parseo tolerante.
    Separa "no sabe extraer entidades" de "sabe, pero no respeta el formato".

Uso:
    python eval.py --label base --out results/base.json
    python eval.py --adapter out/qwen3-0.6b-entidades-es-lora --label ajustado --out results/ajustado.json
    python eval.py --tabla results/base.json results/ajustado.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time

from prepare_data import CLAVES, construir_prompt, normalizar_superficie

# --- Parseo de la salida ---------------------------------------------------

def _primer_objeto(s: str):
    """Primer objeto JSON equilibrado del texto, respetando cadenas y escapes."""
    inicio, prof, en_cadena, escape = None, 0, False, False
    for i, c in enumerate(s):
        if en_cadena:
            if escape:
                escape = False
            elif c == "\\":
                escape = True
            elif c == '"':
                en_cadena = False
            continue
        if c == '"':
            en_cadena = True
        elif c == "{":
            if prof == 0:
                inicio = i
            prof += 1
        elif c == "}" and prof > 0:
            prof -= 1
            if prof == 0 and inicio is not None:
                try:
                    return json.loads(s[inicio:i + 1])
                except json.JSONDecodeError:
                    inicio = None
    return None


def extraer_json(salida: str):
    """Devuelve (objeto, estricto). ``estricto`` es True si la salida entera ya era JSON."""
    t = salida.strip()
    try:
        return json.loads(t), True
    except json.JSONDecodeError:
        pass
    sin_vallas = re.sub(r"```[a-zA-Z]*", " ", t)
    return _primer_objeto(sin_vallas), False


def esquema_ok(obj) -> bool:
    """Objeto con exactamente las tres claves, cada una lista de cadenas."""
    if not isinstance(obj, dict) or set(obj) != set(CLAVES):
        return False
    return all(isinstance(obj[k], list) and all(isinstance(v, str) for v in obj[k]) for k in CLAVES)


def a_conjunto(obj) -> set[tuple[str, str]]:
    """Entidades como conjunto de (clave, superficie normalizada). Vacío si no es usable."""
    if not isinstance(obj, dict):
        return set()
    fuera = set()
    for k in CLAVES:
        v = obj.get(k)
        if isinstance(v, list):
            fuera |= {(k, normalizar_superficie(x)) for x in v if isinstance(x, str) and x.strip()}
    return fuera


# --- Métricas --------------------------------------------------------------

def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def calcular_metricas(registros: list[dict]) -> dict:
    n = len(registros)
    tot = {"tp": 0, "fp": 0, "fn": 0}
    tot_estricto = {"tp": 0, "fp": 0, "fn": 0}
    por_clave = {k: {"tp": 0, "fp": 0, "fn": 0} for k in CLAVES}
    n_estricto = n_tolerante = n_esquema = n_exacto = 0

    for r in registros:
        oro = a_conjunto(r["oro"])
        pred = a_conjunto(r["pred"]) if r["esquema_ok"] else set()

        n_estricto += r["estricto"]
        n_tolerante += r["pred"] is not None
        n_esquema += r["esquema_ok"]
        n_exacto += pred == oro and r["esquema_ok"]

        for cubo, activo in ((tot, True), (tot_estricto, r["estricto"])):
            p = pred if activo else set()
            cubo["tp"] += len(p & oro)
            cubo["fp"] += len(p - oro)
            cubo["fn"] += len(oro - p)

        for k in CLAVES:
            op = {x for x in oro if x[0] == k}
            pp = {x for x in pred if x[0] == k}
            por_clave[k]["tp"] += len(pp & op)
            por_clave[k]["fp"] += len(pp - op)
            por_clave[k]["fn"] += len(op - pp)

    p, r, f1 = _prf(**tot)
    _, _, f1_estricto = _prf(**tot_estricto)
    div = max(n, 1)
    return {
        "n": n,
        "json_valido_estricto": n_estricto / div,
        "json_valido_tolerante": n_tolerante / div,
        "esquema_ok": n_esquema / div,
        "json_exacto": n_exacto / div,
        "micro_precision": p,
        "micro_recall": r,
        "micro_f1": f1,
        "micro_f1_estricto": f1_estricto,
        "por_tipo": {k: dict(zip(("precision", "recall", "f1"), _prf(**v))) for k, v in por_clave.items()},
        "tokens_salida_media": sum(r["n_tokens_salida"] for r in registros) / div,
    }


# --- Tabla para el README --------------------------------------------------

FILAS_TABLA = [
    ("JSON válido (estricto)", "json_valido_estricto", "%"),
    ("JSON válido (tolerante)", "json_valido_tolerante", "%"),
    ("Esquema correcto", "esquema_ok", "%"),
    ("JSON exacto", "json_exacto", "%"),
    ("Micro-F1 entidades", "micro_f1", "f"),
    ("Micro-F1 (solo JSON estricto)", "micro_f1_estricto", "f"),
    ("Precisión / Recall", None, "pr"),
    ("Tokens de salida (media)", "tokens_salida_media", "t"),
]


def _fmt(m: dict, clave, tipo: str) -> str:
    if tipo == "%":
        return f"{100 * m[clave]:.1f} %"
    if tipo == "f":
        return f"{m[clave]:.3f}"
    if tipo == "pr":
        return f"{m['micro_precision']:.3f} / {m['micro_recall']:.3f}"
    return f"{m[clave]:.0f}"


def imprimir_tabla(rutas: list[str]) -> str:
    resultados = []
    for ruta in rutas:
        with open(ruta, encoding="utf-8") as fh:
            resultados.append(json.load(fh))

    nombres = [r.get("etiqueta", os.path.basename(p)) for r, p in zip(resultados, rutas)]
    lineas = ["| Métrica | " + " | ".join(nombres) + " |",
              "|---|" + "---|" * len(nombres)]
    for titulo, clave, tipo in FILAS_TABLA:
        lineas.append(f"| {titulo} | " + " | ".join(_fmt(r["metricas"], clave, tipo) for r in resultados) + " |")

    tabla = "\n".join(lineas)
    pie = (f"\nEvaluado sobre {resultados[0]['metricas']['n']} frases de `test_es` "
           f"(WikiNEuRal), decodificación voraz, modelo base `{resultados[0]['modelo_base']}`.")
    return tabla + "\n" + pie


# --- Evaluación ------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Evalúa extracción de entidades a JSON.")
    p.add_argument("--tabla", nargs="+", metavar="RESULTADO.json",
                   help="no evalúa: imprime la tabla markdown comparando resultados ya calculados")
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--adapter", default=None, help="ruta del adaptador LoRA; omitir para el modelo base")
    p.add_argument("--data", default="data/test.jsonl")
    p.add_argument("--out", default="results/base.json")
    p.add_argument("--label", default=None, help="nombre de la columna en la tabla")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--limit", type=int, default=0, help="evalúa solo las primeras N frases (para probar)")
    args = p.parse_args()

    if args.tabla:
        texto = imprimir_tabla(args.tabla)
        print(texto)
        # se guarda junto a los resultados que se han comparado, no en una ruta fija
        destino = os.path.join(os.path.dirname(args.tabla[0]) or ".", "tabla.md")
        with open(destino, "w", encoding="utf-8") as fh:
            fh.write(texto + "\n")
        print(f"\n(guardada también en {destino})")
        return

    import torch
    from transformers import AutoTokenizer

    from train import cargar_base

    with open(args.data, encoding="utf-8") as fh:
        datos = [json.loads(l) for l in fh]
    if args.limit:
        datos = datos[:args.limit]

    hay_cuda = torch.cuda.is_available()
    dtype = torch.float32
    if hay_cuda:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    tok = AutoTokenizer.from_pretrained(args.adapter or args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"  # imprescindible para generar por lotes

    modelo = cargar_base(args.model, dtype)
    if args.adapter:
        from peft import PeftModel
        modelo = PeftModel.from_pretrained(modelo, args.adapter)
        modelo = modelo.merge_and_unload()  # fusionar LoRA: inferencia más rápida
    modelo.eval()
    if hay_cuda:
        modelo.cuda()

    # Decodificación voraz: sin esto transformers avisa de que temperature se ignora.
    modelo.generation_config.do_sample = False
    for k in ("temperature", "top_p", "top_k"):
        if getattr(modelo.generation_config, k, None) is not None:
            setattr(modelo.generation_config, k, None)

    etiqueta = args.label or ("ajustado" if args.adapter else "base")
    print(f"evaluando '{etiqueta}' sobre {len(datos)} frases "
          f"({'GPU: ' + torch.cuda.get_device_name(0) if hay_cuda else 'CPU'})", flush=True)

    registros, t0 = [], time.time()
    for i in range(0, len(datos), args.batch):
        lote = datos[i:i + args.batch]
        prompts = [construir_prompt(tok, r["texto"]) for r in lote]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(modelo.device) for k, v in enc.items()}

        with torch.inference_mode():
            salida = modelo.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        nuevos = salida[:, enc["input_ids"].shape[1]:]
        textos = tok.batch_decode(nuevos, skip_special_tokens=True)

        for r, bruto, fila_tok in zip(lote, textos, nuevos):
            obj, estricto = extraer_json(bruto)
            registros.append({
                "texto": r["texto"],
                "oro": r["entidades"],
                "salida_cruda": bruto,
                "pred": obj,
                # "null" es JSON valido pero no hay nada que extraer: no cuenta como
                # valido en ninguna de las dos medidas, asi estricto <= tolerante siempre.
                "estricto": bool(estricto and obj is not None),
                "esquema_ok": esquema_ok(obj),
                "n_tokens_salida": int((fila_tok != tok.pad_token_id).sum()),
            })

        hechos = min(i + args.batch, len(datos))
        print(f"  {hechos}/{len(datos)}  ({time.time() - t0:.0f} s)", flush=True)

    metricas = calcular_metricas(registros)
    salida_json = {
        "etiqueta": etiqueta,
        "modelo_base": args.model,
        "adaptador": args.adapter,
        "datos": args.data,
        "minutos": round((time.time() - t0) / 60, 2),
        "metricas": metricas,
        "ejemplos": registros,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(salida_json, fh, ensure_ascii=False, indent=2)

    print(f"\n--- {etiqueta} ---")
    for titulo, clave, tipo in FILAS_TABLA:
        print(f"  {titulo:<32} {_fmt(metricas, clave, tipo)}")
    print(f"\nresultados en {args.out}")


if __name__ == "__main__":
    main()

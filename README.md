# Extracción de entidades a JSON (español)

Ajuste fino de **`Qwen/Qwen3-0.6B`** con **LoRA** para que extraiga personas, organizaciones
y lugares de un texto en español y devuelva **JSON válido conforme a un esquema fijo**, sin
prosa, sin vallas de código y sin claves inventadas.

Todo el entrenamiento y la evaluación caben en una **T4 gratuita de Colab** (~25 min).

```
Entrada:  "Louis Armstrong nació en Nueva Orleans y grabó con la Hot Five."

Salida:   {"personas": ["Louis Armstrong"], "organizaciones": ["Hot Five"], "lugares": ["Nueva Orleans"]}
```

Un modelo de 0.6B puede fallar aquí por dos razones muy distintas:

- **por formato**: escribe `Claro, aquí tienes:` antes del JSON o lo envuelve en vallas de
  código, y entonces `json.loads()` falla y no sirve para llamarlo desde código;
- **por contenido**: devuelve un JSON impecable y conforme al esquema, pero con las listas
  vacías o con entidades inventadas.

Son dos problemas distintos, con causas y soluciones distintas, y **un único número no los
separa**. Por eso aquí se miden por separado: la tabla dice cuánta parte del fallo es formato
y cuánta es contenido, en vez de dar un porcentaje y dejarlo a la imaginación.

## Resultados

> Los números se obtienen ejecutando la celda 9 del notebook
> (`python eval.py --tabla results/base.json results/ajustado.json`), que además los escribe
> en `results/tabla.md`. Sustituye los `__` por esos valores.

| Métrica | base | ajustado |
|---|---|---|
| JSON válido (estricto) | __ % | __ % |
| JSON válido (tolerante) | __ % | __ % |
| Esquema correcto | __ % | __ % |
| JSON exacto | __ % | __ % |
| Micro-F1 entidades | __ | __ |
| Micro-F1 (solo JSON estricto) | __ | __ |
| Precisión / Recall | __ / __ | __ / __ |
| Tokens de salida (media) | __ | __ |

Evaluado sobre **300 frases de `test_es`** de WikiNEuRal, decodificación voraz, sin ningún
ejemplo en el prompt (*zero-shot*) en los dos casos.

## Qué mide cada métrica, y por qué son tres y no una

Un único número escondería justo lo interesante:

| Métrica | Qué significa |
|---|---|
| **JSON válido (estricto)** | `json.loads(salida)` funciona tal cual. Es lo único que te sirve si llamas al modelo desde código. |
| **JSON válido (tolerante)** | Es JSON *después* de quitar vallas de código y texto alrededor. La **diferencia con el estricto es el impuesto de formato**. |
| **Esquema correcto** | Además es un objeto con exactamente las tres claves esperadas, cada una lista de cadenas. |
| **JSON exacto** | El objeto coincide entero con la referencia. |
| **Micro-F1 entidades** | F1 sobre entidades `(tipo, texto)` usando el parseo **tolerante**: mide el *contenido* perdonando el formato. |
| **Micro-F1 (solo JSON estricto)** | El mismo F1 pero contando como fallo todo lo que no era JSON directo. Es el F1 que verías en producción. |

La comparación entre **Micro-F1** y **Micro-F1 (solo JSON estricto)** es lo que separa los dos
modos de fallo: si los dos son igual de bajos, el modelo no sabe extraer entidades; si el
tolerante es alto y el estricto bajo, sabe extraerlas pero no respeta el formato. Y la celda 10
del notebook enseña las salidas crudas para confirmar cuál de los dos casos es.

Detalles de la medición:

- Las entidades se comparan como conjuntos de `(clave, superficie)`, normalizando espacios y
  mayúsculas (NFKC + `casefold`). No queremos medir si respeta las mayúsculas.
- Una salida que no se puede parsear, o que no cumple el esquema, **extrae cero entidades**:
  cuenta como fallo completo de recall. No se rescata a mano.
- El modelo base recibe **el mismo prompt** que el ajustado, y ese prompt ya le pide
  explícitamente que no use vallas de código ni explicaciones. El *baseline* no está
  perjudicado a propósito.
- En los dos casos se desactiva el modo razonamiento de Qwen3 (`enable_thinking=False`).

## Reproducirlo

### En Colab (recomendado)

Abre [`notebook/extraccion_entidades_json.ipynb`](notebook/extraccion_entidades_json.ipynb),
selecciona un entorno con **GPU T4** y ejecuta las celdas en orden. El notebook es autónomo:
escribe los tres scripts, construye el dataset, evalúa el base, entrena, vuelve a evaluar e
imprime la tabla.

### En local

```bash
pip install -r requirements.txt
```

```bash
python prepare_data.py
```

```bash
python eval.py --label base --out results/base.json
```

```bash
python train.py
```

```bash
python eval.py --adapter out/qwen3-0.6b-entidades-es-lora --label ajustado --out results/ajustado.json
```

```bash
python eval.py --tabla results/base.json results/ajustado.json
```

Si el entrenamiento se queda sin memoria:

```bash
python train.py --batch 1 --grad-accum 16 --max-len 512 --gradient-checkpointing
```

## Datos

[`Babelscape/wikineural`](https://huggingface.co/datasets/Babelscape/wikineural), splits
`train_es` / `val_es` / `test_es` (NER en español derivado de Wikipedia, etiquetas IOB2).
De ahí se construyen 4.000 ejemplos de entrenamiento, 200 de validación y 300 de test.

Decisiones que afectan a los números, explícitas:

- **Se descarta el tipo `MISC`.** En WikiNEuRal mezcla nacionalidades, obras y personajes de
  ficción (`Ratchet` y `Clank` están etiquetados `MISC`); no es un tipo que un esquema pueda
  definir sin ambigüedad. Quedan `PER`, `ORG` y `LOC`.
- **Un 10 % de los ejemplos no tiene ninguna entidad**, para que el modelo aprenda a devolver
  listas vacías en lugar de inventarse algo. Misma proporción en los tres splits.
- `ner_tags` viene como enteros **sin nombres de clase** en los metadatos del dataset, así que
  el mapeo IOB2 va fijo en `prepare_data.py`, verificado contra filas reales.
- Los tokens se vuelven a unir con un detokenizador cuya decisión de espaciado depende solo
  del token actual y el anterior. Eso garantiza que **toda entidad aparece literalmente en el
  texto**, y `prepare_data.py` lo comprueba ejemplo a ejemplo (0 descartes por este motivo).
- Deduplicación por texto **entre splits**, procesando `test` primero, para que no haya fuga
  del test al entrenamiento (0 duplicados encontrados).
- Frases de 6 a 60 tokens, semilla fija (`--seed 13`). `data/` no se versiona porque se
  regenera igual con `python prepare_data.py`.

## Entrenamiento

| | |
|---|---|
| Modelo base | `Qwen/Qwen3-0.6B` |
| Método | LoRA (`r=16`, `alpha=32`, `dropout=0.05`) sobre las 7 proyecciones de atención y MLP |
| Pérdida | solo sobre la respuesta; el prompt va enmascarado con `-100` |
| Épocas / batch | 2 / 4 × 4 pasos de acumulación (efectivo 16) |
| LR / scheduler | `2e-4`, cosine, 3 % de warmup |
| Precisión | pesos en fp32 + precisión mixta fp16 (bf16 si la GPU lo soporta) |

Dos decisiones que no son cosméticas:

- **Los pesos se cargan en fp32, no en fp16.** Una T4 es Turing y no tiene bf16; si se cargan
  los pesos en fp16 los propios parámetros LoRA se actualizan en fp16 y el entrenamiento se
  desestabiliza. Con fp32 + `fp16=True` el `Trainer` mantiene copia maestra en fp32 y escala
  el gradiente.
- **Los ejemplos que no caben en `--max-len` se descartan, no se truncan.** Un JSON truncado
  enseñaría al modelo a no cerrar el objeto, que es exactamente el fallo que queremos eliminar.

No se usa TRL a propósito: el enmascarado del prompt y el colador están escritos a mano, que
es la parte que conviene tener a la vista.

## Estructura

```
prepare_data.py     esquema + prompt + parseo, y construcción de los splits
train.py            ajuste fino LoRA
eval.py             evaluación (y `--tabla` para generar la tabla del README)
notebook/           notebook de Colab, 12 celdas, autónomo
tools/build_notebook.py   genera el notebook desde los .py (`--check` avisa si se desincroniza)
tests/test_tarea.py esquema, detokenización, parseo y métricas (sin GPU)
results/            salidas de la evaluación: métricas y las 300 respuestas crudas
```

`train.py` y `eval.py` importan el prompt de `prepare_data.py`. Si estuviera copiado en dos
sitios, editar uno solo introduciría un sesgo train/eval silencioso: se entrenaría con un
formato y se mediría con otro.

## Tests

Las métricas solo valen si el parseo y la comparación son correctos, así que esa parte está
cubierta. No necesitan GPU ni descargar el modelo:

```bash
python tests/test_tarea.py
```

14 pruebas sobre lo que falsearía los números sin avisar: que toda entidad de referencia
aparece literalmente en el texto, los spans IOB2 (incluido un `I-` suelto sin `B-` previo),
el parseo estricto frente al tolerante en 14 formas distintas de salida (vallas de código,
prosa delante y detrás, `null`, objeto sin cerrar, llaves dentro de una cadena, dos objetos
seguidos), que **el JSON válido estricto nunca puede superar al tolerante**, y las métricas
contra un caso calculado a mano.

## Limitaciones

- WikiNEuRal está anotado **automáticamente** a partir de Wikipedia, así que las referencias
  tienen ruido; parte del F1 que falta son errores de la anotación, no del modelo.
- Frases sueltas de Wikipedia de 6 a 60 tokens. No dice nada sobre documentos largos,
  lenguaje coloquial ni dominios técnicos.
- Solo español y solo tres tipos de entidad.
- 300 frases de test: suficiente para separar un 20 % de un 95 %, no para distinguir dos
  configuraciones que difieran en un punto.

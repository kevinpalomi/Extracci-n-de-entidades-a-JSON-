"""Tests de la definición de la tarea y del parseo de la evaluación.

No necesitan GPU ni descargar el modelo: cubren justo la parte donde un error pasaría
desapercibido y falsearía los números del README.

    python tests/test_tarea.py          # o: pytest tests/
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval import a_conjunto, calcular_metricas, esquema_ok, extraer_json  # noqa: E402
from prepare_data import (  # noqa: E402
    CLAVES,
    a_json,
    construir_registro,
    detok,
    extraer_spans,
    normalizar_superficie,
)

ORO = {"personas": ["Louis Armstrong"], "organizaciones": [], "lugares": ["Nueva Orleans"]}
BUENO = '{"personas": ["Louis Armstrong"], "organizaciones": [], "lugares": ["Nueva Orleans"]}'


# --- detokenización y spans -------------------------------------------------

def test_detok_pega_puntuacion():
    assert detok(["El", "11", "de", "enero", ",", "en", "(", "Berlín", ")", "."]) == \
        "El 11 de enero, en (Berlín)."
    assert detok([]) == ""
    assert detok(["¿", "Quién", "?"]) == "¿Quién?"


def test_entidades_son_subcadenas_literales():
    """La propiedad que hace que la tarea esté bien planteada: toda entidad está en el texto."""
    casos = [
        (["Louis", "Armstrong", "nació", "en", "Nueva", "Orleans", "."], [1, 2, 0, 0, 5, 6, 0]),
        (["Vivió", "en", "Washington", ",", "D.C.", "."], [0, 0, 5, 6, 6, 0]),
        (["El", "(", "Real", "Madrid", ")", "ganó", "."], [0, 0, 3, 4, 0, 0, 0]),
    ]
    for tokens, tags in casos:
        texto, entidades, _ = construir_registro(tokens, tags)
        for clave in CLAVES:
            for superficie in entidades[clave]:
                assert superficie in texto, f"{superficie!r} no está en {texto!r}"


def test_spans_iob2():
    # B-LOC I-LOC, B-ORG I-ORG I-ORG, B-MISC
    assert extraer_spans([0, 5, 6, 0, 3, 4, 4, 0, 7]) == [("LOC", 1, 3), ("ORG", 4, 7), ("MISC", 8, 9)]
    # un I- suelto sin B- previo se trata como inicio de entidad, no se pierde
    assert extraer_spans([0, 2, 2, 0]) == [("PER", 1, 3)]
    assert extraer_spans([0, 0, 0]) == []


def test_misc_se_descarta_y_se_cuenta():
    _, entidades, n_misc = construir_registro(["Jugó", "a", "Ratchet", "y", "Clank"], [0, 0, 7, 0, 7])
    assert n_misc == 2
    assert all(not entidades[k] for k in CLAVES)


def test_entidades_sin_repeticiones_y_en_orden():
    tokens = ["Madrid", "y", "Lugo", "y", "Madrid"]
    _, entidades, _ = construir_registro(tokens, [5, 0, 5, 0, 5])
    assert entidades["lugares"] == ["Madrid", "Lugo"]


def test_a_json_tres_claves_en_orden_y_acentos_literales():
    s = a_json({"lugares": ["Perú"]})
    assert s == '{"personas": [], "organizaciones": [], "lugares": ["Perú"]}'
    assert "\\u" not in s


# --- parseo de la salida del modelo ----------------------------------------

def test_parseo_estricto_y_tolerante():
    casos = [
        # (salida, estricto esperado, esquema esperado)
        (BUENO, True, True),
        ("Claro, aquí tienes:\n" + BUENO, False, True),
        ("```json\n" + BUENO + "\n```", False, True),
        ("Vale:\n```json\n" + BUENO + "\n```\nEspero que sirva.", False, True),
        (BUENO.replace("Orleans", "Orle\\u00e1ns"), True, True),
        ('{"personas": ["Chico de {llaves}"], "organizaciones": [], "lugares": []}', True, True),
        (BUENO + "\n" + '{"personas": [], "organizaciones": [], "lugares": []}', False, True),
        ('{"people": ["X"], "orgs": [], "locs": []}', True, False),
        ('{"personas": [], "lugares": []}', True, False),
        ('{"personas": "Louis", "organizaciones": [], "lugares": []}', True, False),
        ('{"personas": ["Louis Armstrong"', False, False),
        ("No encuentro entidades en el texto.", False, False),
        ("null", False, False),          # JSON válido pero no hay nada que extraer
        ("[1, 2, 3]", True, False),      # JSON válido, esquema incorrecto
    ]
    for salida, esp_estricto, esp_esquema in casos:
        obj, estricto = extraer_json(salida)
        estricto = bool(estricto and obj is not None)
        assert estricto == esp_estricto, f"estricto {salida!r}: {estricto} != {esp_estricto}"
        assert esquema_ok(obj) == esp_esquema, f"esquema {salida!r}"


def test_normalizacion_generosa_con_mayusculas_y_espacios():
    assert normalizar_superficie("  NUEVA   orleans ") == normalizar_superficie("Nueva Orleans")
    assert a_conjunto({"personas": ["LOUIS ARMSTRONG"], "organizaciones": [], "lugares": []}) == \
        {("personas", "louis armstrong")}


def test_a_conjunto_ignora_basura_sin_romperse():
    assert a_conjunto(None) == set()
    assert a_conjunto([1, 2]) == set()
    assert a_conjunto({"personas": [1, None, "", "  ", "Ana"]}) == {("personas", "ana")}


# --- métricas ---------------------------------------------------------------

def _registro(salida, oro=ORO):
    obj, estricto = extraer_json(salida)
    return {"texto": "t", "oro": oro, "salida_cruda": salida, "pred": obj,
            "estricto": bool(estricto and obj is not None),
            "esquema_ok": esquema_ok(obj), "n_tokens_salida": 30}


def test_metricas_calculadas_a_mano():
    m = calcular_metricas([
        _registro(BUENO),                                 # perfecto y estricto
        _registro("Claro:\n```json\n" + BUENO + "\n```"),  # perfecto, pero no estricto
        _registro('{"personas": ["LOUIS ARMSTRONG"], "organizaciones": [], "lugares": []}'),
        _registro("No lo sé."),                            # inservible
    ])
    assert m["n"] == 4
    assert m["json_valido_estricto"] == 2 / 4
    assert m["json_valido_tolerante"] == 3 / 4
    assert m["esquema_ok"] == 3 / 4
    assert m["json_exacto"] == 2 / 4
    # oro: 8 entidades. aciertos: 2 + 2 + 1 (mayúsculas normalizadas) + 0 = 5, sin falsos positivos
    assert m["micro_precision"] == 1.0
    assert m["micro_recall"] == 5 / 8
    # el impuesto de formato: el F1 estricto es peor que el tolerante
    assert m["micro_f1_estricto"] < m["micro_f1"]


def test_estricto_nunca_supera_tolerante():
    for salida in (BUENO, "null", "[1]", "```json\n" + BUENO + "\n```", "nada", "3"):
        m = calcular_metricas([_registro(salida)])
        assert m["json_valido_estricto"] <= m["json_valido_tolerante"], salida


def test_salida_inservible_cuenta_como_recall_cero():
    m = calcular_metricas([_registro("No lo sé.")])
    assert m["micro_recall"] == 0.0
    assert m["micro_f1"] == 0.0


def test_oro_vacio_y_prediccion_vacia_es_exacto():
    vacio = {k: [] for k in CLAVES}
    m = calcular_metricas([_registro(a_json(vacio), oro=vacio)])
    assert m["json_exacto"] == 1.0
    assert m["micro_f1"] == 0.0  # no hay entidades que encontrar: F1 no está definido, se reporta 0


def test_falsos_positivos_bajan_la_precision():
    vacio = {k: [] for k in CLAVES}
    m = calcular_metricas([_registro('{"personas": ["Inventada"], "organizaciones": [], "lugares": []}',
                                     oro=vacio)])
    assert m["micro_precision"] == 0.0


if __name__ == "__main__":
    pruebas = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    fallos = 0
    for nombre, fn in pruebas:
        try:
            fn()
            print(f"  OK    {nombre}")
        except AssertionError as e:
            fallos += 1
            print(f"  FALLO {nombre}: {e}")
    print(f"\n{len(pruebas) - fallos}/{len(pruebas)} pruebas pasan")
    sys.exit(1 if fallos else 0)

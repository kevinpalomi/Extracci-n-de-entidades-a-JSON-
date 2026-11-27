"""Ajuste fino con LoRA de un modelo pequeño para extraer entidades a JSON.

Pensado para una T4 gratuita de Colab. SFT clásico con la pérdida calculada solo sobre la
respuesta (el prompt va enmascarado con -100), sin TRL: el bucle es `Trainer` de
transformers y el enmascarado se hace a mano, que es la parte que conviene tener a la vista.

Uso:
    python train.py
    python train.py --batch 1 --grad-accum 16 --max-len 512 --gradient-checkpointing
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

from prepare_data import construir_prompt


def cargar_base(model_id: str, dtype):
    """`torch_dtype` pasó a llamarse `dtype`; aceptamos las dos para no atarnos a una versión."""
    try:
        return AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, attn_implementation="sdpa")
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, attn_implementation="sdpa")


class DatosSFT(Dataset):
    """Lee un .jsonl y arma input_ids + labels con el prompt enmascarado."""

    def __init__(self, ruta: str, tok, max_len: int):
        self.ejemplos: list[dict] = []
        self.n_descartados = 0

        with open(ruta, encoding="utf-8") as fh:
            for linea in fh:
                r = json.loads(linea)
                ids_prompt = tok(construir_prompt(tok, r["texto"]), add_special_tokens=False)["input_ids"]
                # El eos cierra la respuesta: sin él el modelo no aprende a parar.
                ids_resp = tok(r["objetivo"] + tok.eos_token, add_special_tokens=False)["input_ids"]

                if len(ids_prompt) + len(ids_resp) > max_len:
                    # Se descarta en lugar de truncar: un JSON cortado enseñaría al modelo a
                    # no cerrar el objeto, que es justo el fallo que queremos eliminar.
                    self.n_descartados += 1
                    continue

                self.ejemplos.append({
                    "input_ids": ids_prompt + ids_resp,
                    "labels": [-100] * len(ids_prompt) + list(ids_resp),
                })

    def __len__(self) -> int:
        return len(self.ejemplos)

    def __getitem__(self, i: int) -> dict:
        return self.ejemplos[i]


class Colador:
    """Relleno a derecha; el relleno no cuenta ni en la atención ni en la pérdida."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, lote: list[dict]) -> dict:
        ancho = max(len(x["input_ids"]) for x in lote)
        input_ids, labels, attn = [], [], []
        for x in lote:
            hueco = ancho - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [self.pad_id] * hueco)
            labels.append(x["labels"] + [-100] * hueco)
            attn.append([1] * len(x["input_ids"]) + [0] * hueco)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
        }


def main() -> None:
    p = argparse.ArgumentParser(description="Ajuste fino LoRA para extracción de entidades a JSON.")
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="out/qwen3-0.6b-entidades-es-lora")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max-len", type=int, default=640)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--gradient-checkpointing", action="store_true",
                   help="menos memoria, ~30% más lento; úsalo si da CUDA out of memory")
    p.add_argument("--seed", type=int, default=13)
    args = p.parse_args()

    set_seed(args.seed)
    hay_cuda = torch.cuda.is_available()
    if hay_cuda:
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("AVISO: sin GPU. Esto funciona pero es inviable salvo para una prueba rápida.")

    # En una T4 (Turing) no hay bf16. Y cargar los pesos directamente en fp16 haría que los
    # parámetros LoRA se actualizasen en fp16: inestable. Pesos en fp32 y precisión mixta
    # vía Trainer, que mantiene copia maestra fp32 y escala el gradiente.
    usar_bf16 = hay_cuda and torch.cuda.is_bf16_supported()
    usar_fp16 = hay_cuda and not usar_bf16
    print(f"precisión mixta: {'bf16' if usar_bf16 else 'fp16' if usar_fp16 else 'ninguna (fp32)'}")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    entrena = DatosSFT(os.path.join(args.data, "train.jsonl"), tok, args.max_len)
    valida = DatosSFT(os.path.join(args.data, "val.jsonl"), tok, args.max_len)
    print(f"train: {len(entrena)} ejemplos (descartados por longitud: {entrena.n_descartados})")
    print(f"val  : {len(valida)} ejemplos (descartados por longitud: {valida.n_descartados})")
    if not len(entrena):
        raise SystemExit("train.jsonl vacío: ejecuta antes prepare_data.py")

    modelo = cargar_base(args.model, torch.float32)
    modelo.config.use_cache = False

    from peft import LoraConfig, get_peft_model

    modelo = get_peft_model(modelo, LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    modelo.print_trainable_parameters()

    if args.gradient_checkpointing:
        modelo.enable_input_require_grads()

    cfg = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        max_grad_norm=1.0,
        logging_steps=20,
        save_strategy="no",          # el adaptador se guarda a mano al final
        report_to="none",            # sin wandb en Colab
        bf16=usar_bf16,
        fp16=usar_fp16,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.gradient_checkpointing else None,
        remove_unused_columns=False,
        dataloader_num_workers=2,
        seed=args.seed,
    )

    entrenador = Trainer(
        model=modelo,
        args=cfg,
        train_dataset=entrena,
        eval_dataset=valida,
        data_collator=Colador(tok.pad_token_id),
    )

    # Pérdida en validación antes y después: el control más barato de que algo ha aprendido.
    perdida_antes = entrenador.evaluate()["eval_loss"]
    print(f"pérdida val (antes): {perdida_antes:.4f}")

    t0 = time.time()
    entrenador.train()
    minutos = (time.time() - t0) / 60

    perdida_despues = entrenador.evaluate()["eval_loss"]
    print(f"pérdida val (después): {perdida_despues:.4f}")

    os.makedirs(args.out, exist_ok=True)
    modelo.save_pretrained(args.out)
    tok.save_pretrained(args.out)

    with open(os.path.join(args.out, "metadatos.json"), "w", encoding="utf-8") as fh:
        json.dump({
            "modelo_base": args.model,
            "n_train": len(entrena),
            "n_val": len(valida),
            "perdida_val_antes": perdida_antes,
            "perdida_val_despues": perdida_despues,
            "minutos_entrenamiento": round(minutos, 2),
            "gpu": torch.cuda.get_device_name(0) if hay_cuda else None,
            "args": vars(args),
        }, fh, ensure_ascii=False, indent=2)

    print(f"\nadaptador guardado en {args.out}  ({minutos:.1f} min)")


if __name__ == "__main__":
    main()

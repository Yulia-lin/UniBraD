from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path

import torch

from ..config import BAGEL_CODE


def _bagel_module(name):
    if BAGEL_CODE is None:
        return import_module(f"unified_model.{name}")
    path = str(BAGEL_CODE)
    if path not in sys.path:
        sys.path.insert(0, path)
    return import_module(name)


def load_bagel_model(model_path: Path, device: torch.device, *, vae_dtype=None):
    from accelerate import init_empty_weights, load_checkpoint_and_dispatch

    bagel = _bagel_module("modeling.bagel")
    load_ae = _bagel_module("modeling.autoencoder").load_ae
    tokenizer_cls = _bagel_module("modeling.qwen2").Qwen2Tokenizer
    add_special_tokens = _bagel_module("data.data_utils").add_special_tokens

    llm_config = bagel.Qwen2Config.from_json_file(str(model_path / "llm_config.json"))
    llm_config.qk_norm = True
    llm_config.tie_word_embeddings = False
    llm_config.layer_module = "Qwen2MoTDecoderLayer"
    vit_config = bagel.SiglipVisionConfig.from_json_file(str(model_path / "vit_config.json"))
    vit_config.rope = False
    vit_config.num_hidden_layers -= 1
    vae_model, vae_config = load_ae(str(model_path / "ae.safetensors"))
    config = bagel.BagelConfig(
        visual_gen=True,
        visual_und=True,
        llm_config=llm_config,
        vit_config=vit_config,
        vae_config=vae_config,
        vit_max_num_patch_per_side=70,
        connector_act="gelu_pytorch_tanh",
        latent_patch_size=2,
        max_latent_size=64,
    )
    with init_empty_weights():
        language_model = bagel.Qwen2ForCausalLM(llm_config)
        vit_model = bagel.SiglipVisionModel(vit_config)
        bagel_model = bagel.Bagel(language_model, vit_model, config)
        bagel_model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)
    bagel_model = load_checkpoint_and_dispatch(
        bagel_model,
        checkpoint=str(model_path / "ema.safetensors"),
        device_map={"": str(device)},
        dtype=torch.bfloat16,
        offload_buffers=True,
    )
    tokenizer = tokenizer_cls.from_pretrained(model_path)
    tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)
    vae_model = vae_model.to(device=device, dtype=vae_dtype).eval()
    for parameter in vae_model.parameters():
        parameter.requires_grad = False
    return bagel_model, vae_model, tokenizer, new_token_ids, config


def apply_lora(bagel_model):
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "q_proj_moe_gen", "v_proj_moe_gen", "k_proj_moe_gen", "o_proj_moe_gen"],
        bias="none",
        task_type=None,
    )
    bagel_model.language_model = get_peft_model(bagel_model.language_model, config)
    return bagel_model


def get_embed_tokens(bagel_model):
    language_model = bagel_model.language_model
    if hasattr(language_model, "base_model"):
        return language_model.model.model.embed_tokens
    return language_model.model.embed_tokens


def load_editing_inferencer(model_path: Path, device: torch.device):
    model, vae_model, tokenizer, new_token_ids, _ = load_bagel_model(model_path, device)
    image_transform = _bagel_module("data.transforms").ImageTransform
    if BAGEL_CODE is None:
        from .bagel.interleave_inferencer import InterleaveInferencer
    else:
        from runpy import run_path

        InterleaveInferencer = run_path(str(BAGEL_CODE / "inferencer.py"))["InterleaveInferencer"]

    return InterleaveInferencer(
        model=model.eval(),
        vae_model=vae_model,
        tokenizer=tokenizer,
        vae_transform=image_transform(1024, 512, 16),
        vit_transform=image_transform(980, 224, 14),
        new_token_ids=new_token_ids,
    )

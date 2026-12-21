import torch
import torch.nn.functional as F
from unified_model.modeling.loading import get_embed_tokens


@torch.no_grad()
def generate_caption(
    bagel_model,
    fmri_encoder,
    voxels,
    roi_labels,
    subject_key,
    tokenizer,
    new_token_ids,
    device,
    brain_vit_pos_ids,
    max_length=100,
    temperature=0.0,
    generator=None,
):
    """Generate caption via vit-connector path."""
    brain_feats = fmri_encoder(voxels, roi_labels, subject_key, device)
    connector_out = bagel_model.connector(brain_feats[0])
    pos_emb = bagel_model.vit_pos_embed(brain_vit_pos_ids.to(device))
    brain_vit_tokens = (connector_out + pos_emb).to(torch.bfloat16)
    N = brain_vit_tokens.shape[0]

    prompt_ids = tokenizer.encode("Describe the visual content of this brain activity:")
    bos_id = new_token_ids["bos_token_id"]
    eos_id = new_token_ids["eos_token_id"]
    soi_id = new_token_ids["start_of_image"]
    eoi_id = new_token_ids["end_of_image"]

    generated_part = []
    n_gen = 0
    for _ in range(max_length):
        text_ids_list = [bos_id, soi_id, eoi_id] + prompt_ids + generated_part

        seq_len = 1 + 1 + N + 1 + len(prompt_ids) + n_gen
        bos_p = 0
        soi_p = 1
        vit_s = 2
        vit_e = 2 + N
        eoi_p = vit_e
        txt_s = eoi_p + 1
        text_positions = [bos_p, soi_p, eoi_p] + list(range(txt_s, txt_s + len(prompt_ids) + n_gen))

        text_ids_tensor = torch.tensor(text_ids_list, device=device, dtype=torch.long)
        text_idx_tensor = torch.tensor(text_positions, device=device, dtype=torch.long)
        vit_idx_tensor = torch.arange(vit_s, vit_e, device=device, dtype=torch.long)
        pos_ids = torch.arange(seq_len, device=device, dtype=torch.long)

        emb = get_embed_tokens(bagel_model)(text_ids_tensor)
        seq = emb.new_zeros(seq_len, bagel_model.hidden_size)
        seq[text_idx_tensor] = emb
        seq[vit_idx_tensor] = brain_vit_tokens.to(emb.dtype)

        extra = {}
        if bagel_model.use_moe:
            und = torch.cat([text_idx_tensor, vit_idx_tensor])
            extra.update(packed_und_token_indexes=und, packed_gen_token_indexes=None)

        causal = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=emb.dtype),
            diagonal=1,
        )
        h = bagel_model.language_model(
            packed_sequence=seq,
            sample_lens=[seq_len],
            attention_mask=[causal],
            packed_position_ids=pos_ids,
            **extra,
        )
        logits = bagel_model.language_model.lm_head(h[seq_len - 1 : seq_len])[0]
        if temperature > 0:
            next_id = torch.multinomial(
                F.softmax(logits / temperature, dim=-1),
                1,
                generator=generator,
            ).item()
        else:
            next_id = logits.argmax().item()
        if next_id == eos_id:
            break
        generated_part.append(next_id)
        n_gen += 1

    return tokenizer.decode(generated_part)


@torch.no_grad()
def eeg_to_brain_vit_tokens(bagel_model, eeg_encoder, eeg, device, brain_vit_pos_ids):
    eeg = eeg.unsqueeze(0).to(device)
    brain_feats = eeg_encoder(eeg)[0]
    connector_out = bagel_model.connector(brain_feats)
    pos_emb = bagel_model.vit_pos_embed(brain_vit_pos_ids.to(device))
    return (connector_out + pos_emb).to(torch.bfloat16)


@torch.no_grad()
def generate_caption_from_eeg(
    bagel_model,
    eeg_encoder,
    eeg,
    tokenizer,
    new_token_ids,
    device,
    brain_vit_pos_ids,
    max_length=100,
    temperature=0.7,
):
    brain_vit_tokens = eeg_to_brain_vit_tokens(bagel_model, eeg_encoder, eeg, device, brain_vit_pos_ids)
    N = brain_vit_tokens.shape[0]
    prompt_ids = tokenizer.encode("Describe the visual content of this brain activity:")
    bos_id = new_token_ids["bos_token_id"]
    eos_id = new_token_ids["eos_token_id"]
    soi_id = new_token_ids["start_of_image"]
    eoi_id = new_token_ids["end_of_image"]

    generated_part = []
    n_gen = 0
    for _ in range(max_length):
        text_ids_list = [bos_id, soi_id, eoi_id] + prompt_ids + generated_part
        seq_len = 1 + 1 + N + 1 + len(prompt_ids) + n_gen
        bos_p = 0
        soi_p = 1
        vit_s = 2
        vit_e = 2 + N
        eoi_p = vit_e
        txt_s = eoi_p + 1
        text_positions = [bos_p, soi_p, eoi_p] + list(range(txt_s, txt_s + len(prompt_ids) + n_gen))

        text_ids_tensor = torch.tensor(text_ids_list, device=device, dtype=torch.long)
        text_idx_tensor = torch.tensor(text_positions, device=device, dtype=torch.long)
        vit_idx_tensor = torch.arange(vit_s, vit_e, device=device, dtype=torch.long)
        pos_ids = torch.arange(seq_len, device=device, dtype=torch.long)

        emb = get_embed_tokens(bagel_model)(text_ids_tensor)
        seq = emb.new_zeros(seq_len, bagel_model.hidden_size)
        seq[text_idx_tensor] = emb
        seq[vit_idx_tensor] = brain_vit_tokens.to(emb.dtype)

        extra = {}
        if bagel_model.use_moe:
            und = torch.cat([text_idx_tensor, vit_idx_tensor])
            extra.update(packed_und_token_indexes=und, packed_gen_token_indexes=None)

        causal = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=emb.dtype),
            diagonal=1,
        )
        h = bagel_model.language_model(
            packed_sequence=seq,
            sample_lens=[seq_len],
            attention_mask=[causal],
            packed_position_ids=pos_ids,
            **extra,
        )
        logits = bagel_model.language_model.lm_head(h[seq_len - 1 : seq_len])[0]
        if temperature > 0:
            next_id = torch.multinomial(F.softmax(logits / temperature, dim=-1), 1).item()
        else:
            next_id = logits.argmax().item()
        if next_id == eos_id:
            break
        generated_part.append(next_id)
        n_gen += 1

    return tokenizer.decode(generated_part)

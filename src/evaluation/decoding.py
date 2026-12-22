"""Bounded greedy and beam-search decoding for autoregressive inference."""

import torch


@torch.inference_mode()
def greedy_decode(model, source, *, bos_id=2, eos_id=3, pad_id=0, max_new_tokens=64):
    if max_new_tokens < 1 or max_new_tokens + 1 > model.max_length:
        raise ValueError("Generation must fit the model positional capacity")
    was_training = model.training
    model.eval()
    try:
        memory, src_mask = model.encode(source)
        output = torch.full((source.size(0), 1), bos_id, dtype=torch.long, device=source.device)
        finished = torch.zeros(source.size(0), dtype=torch.bool, device=source.device)
        for _ in range(max_new_tokens):
            logits = model.decode(output, memory, src_mask)[:, -1].clone()
            logits[:, [pad_id, bos_id]] = float("-inf")
            token = logits.argmax(-1)
            token = torch.where(finished, torch.full_like(token, pad_id), token)
            output = torch.cat((output, token[:, None]), dim=1)
            finished |= token.eq(eos_id)
            if finished.all():
                break
        return output
    finally:
        model.train(was_training)


@torch.inference_mode()
def beam_search_decode(
    model,
    source,
    *,
    beam_size: int = 4,
    length_penalty: float = 0.8,
    bos_id: int = 2,
    eos_id: int = 3,
    pad_id: int = 0,
    max_new_tokens: int = 96,
):
    """Single-sequence beam search with Vaswani et al. (Section 6.1) length penalty."""
    if source.ndim != 2 or source.size(0) != 1:
        raise ValueError("beam_search_decode expects a single-sequence batch [1, S]")
    if beam_size < 1:
        raise ValueError("beam_size must be positive")
    if max_new_tokens < 1 or max_new_tokens + 1 > model.max_length:
        raise ValueError("Generation must fit the model positional capacity")

    was_training = model.training
    model.eval()

    def norm_score(seq_len: int, raw_score: float) -> float:
        return raw_score / (((5.0 + seq_len) / 6.0) ** length_penalty)

    try:
        memory, src_mask = model.encode(source)
        beams = [(torch.tensor([[bos_id]], dtype=torch.long, device=source.device), 0.0)]
        completed = []

        for _ in range(max_new_tokens):
            if not beams:
                break
            seq_batch = torch.cat([seq for seq, _ in beams], dim=0)
            mem_batch = memory.expand(len(beams), -1, -1)
            msk_batch = src_mask.expand(len(beams), -1, -1, -1)
            logits = model.decode(seq_batch, mem_batch, msk_batch)[:, -1, :].clone()
            logits[:, [pad_id, bos_id]] = float("-inf")
            log_probs = torch.log_softmax(logits, dim=-1)
            top_k = min(beam_size * 2, log_probs.size(-1))
            topk_vals, topk_ids = log_probs.topk(top_k, dim=-1)

            candidates = []
            for idx, (seq, score) in enumerate(beams):
                for k in range(top_k):
                    tok = topk_ids[idx, k].item()
                    new_score = score + topk_vals[idx, k].item()
                    new_seq = torch.cat([seq, torch.tensor([[tok]], dtype=torch.long, device=source.device)], dim=1)
                    if tok == eos_id:
                        completed.append((new_seq, new_score))
                    else:
                        candidates.append((new_seq, new_score))

            candidates.sort(key=lambda item: norm_score(item[0].size(1), item[1]), reverse=True)
            beams = candidates[:beam_size]
            if len(completed) >= beam_size:
                best_done = max(norm_score(seq.size(1), score) for seq, score in completed)
                best_active = norm_score(max_new_tokens + 1, beams[0][1]) if beams else float("-inf")
                if best_done >= best_active:
                    break

        pool = completed if completed else beams
        best_seq, _ = max(pool, key=lambda item: norm_score(item[0].size(1), item[1]))
        return best_seq
    finally:
        model.train(was_training)

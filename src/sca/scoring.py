"""Frozen-model scoring, same token boundaries and candidate strings as edit_relations.py.

layer is the one-based block index. delta is added to the last name position
of each unmodified prompt, once. Equal-length batches require no padding.
"""
from collections import defaultdict
import torch


def prompt_ids(tok, name, suffix, prefix=None):
    """Return full prompt token IDs and zero-based final name token.

    A non-None prefix replaces the start marker and its trailing space.
    """
    head = ((tok.bos_token or '\n') + ' ' if prefix is None else prefix) + name
    base = tok.encode(head, add_special_tokens=False)
    ids = tok.encode(head + suffix, add_special_tokens=False)
    if not base or len(ids) <= len(base) or ids[:len(base)] != base:
        raise ValueError(f'Invalid name token prefix for {name!r}')
    return ids, len(base) - 1


def _batches(model, tok, names, suffix, layer, batch, prefix):
    if not 1 <= layer <= len(model.model.layers) or batch < 1 or not len(names):
        raise ValueError('Check layer, batch and names')
    groups, prompts = defaultdict(list), {}
    for i, n in enumerate(names):
        if n not in prompts:
            prompts[n] = prompt_ids(tok, n, suffix, prefix)
        ids, pos = prompts[n]
        groups[len(ids)].append((i, ids, pos))
    for group in groups.values():
        for off in range(0, len(group), batch):
            indices, inputs, positions = zip(*group[off:off + batch])
            yield tuple(torch.tensor(array, device=model.device, dtype=torch.long)
                        for array in (indices, inputs, positions))


def _forward(model, ids, positions, layer, delta=None, cache=False):
    collected = []
    rows = torch.arange(len(ids), device=ids.device)

    def on_block(_, args, output):
        state = output[0] if isinstance(output, tuple) else output
        if not cache:
            collected.append(state[rows, positions].float())
        if delta is not None:
            edited = state.clone()
            edited[rows, positions] = (state[rows, positions].float() + delta).to(state.dtype)
            return (edited, *output[1:]) if isinstance(output, tuple) else edited

    handle = model.model.layers[layer - 1].register_forward_hook(on_block)
    try:
        output = model.model(ids, use_cache=cache)
    finally:
        handle.remove()
    return (None if cache else collected[0], output.last_hidden_state[:, -1].float(),
            output.past_key_values if cache else None)


@torch.no_grad()
def get_states(model, tok, names, suffix, layer, batch=16, *, prefix=None):
    """Return [N,D] name states and [N,D] final pre-head prompt states."""
    h = torch.empty((len(names), model.config.hidden_size), device=model.device,
                    dtype=torch.float32)
    o = torch.empty_like(h)
    for ix, ids, pos in _batches(model, tok, names, suffix, layer, batch, prefix):
        hidden, obj, _ = _forward(model, ids, pos, layer)
        h[ix], o[ix] = hidden, obj
    return h, o


@torch.no_grad()
def score(model, tok, names, suffix, layer, values, delta=None, batch=32, *, prefix=None):
    """Return [N,V] summed token log probabilities on model.device."""
    if delta is not None:
        if tuple(delta.shape) != (len(names), model.config.hidden_size):
            raise ValueError('Expected delta of shape [N, hidden_size]')
        delta = delta.to(device=model.device, dtype=torch.float32)
    options = [tok.encode(' ' + v, add_special_tokens=False) for v in values]
    if not options or not all(options):
        raise ValueError('Expected nonempty candidate strings')
    first_ids = torch.tensor([v[0] for v in options], device=model.device)
    tails = [(j, torch.tensor(v, device=model.device))
             for j, v in enumerate(options) if len(v) > 1]
    result = torch.empty((len(names), len(options)), device=model.device, dtype=torch.float32)
    for ix, ids, pos in _batches(model, tok, names, suffix, layer, batch, prefix):
        edit = None if delta is None else delta[ix]
        _, obj, past = _forward(model, ids, pos, layer, edit, cache=True)
        lp = model.lm_head(obj).float().log_softmax(-1).index_select(1, first_ids)
        for j, v in tails:
            continuation = v[:-1].expand(len(ix), -1).contiguous()
            more = model.model(continuation, past_key_values=past, use_cache=True)
            logits = model.lm_head(more.last_hidden_state).float().log_softmax(-1)
            lp[:, j] += logits.gather(-1, v[1:][None, :, None].expand(len(ix), -1, 1)).sum((1, 2))
            past = more.past_key_values
            past.crop(-(len(v) - 1))
            del logits, more
        result[ix] = lp
    return result

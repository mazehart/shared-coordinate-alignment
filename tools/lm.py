"""A subject model and the prompt mechanics every tool shares, for any of the subject models (tools/models.py).

load        tokenizer and model (bfloat16 by default, sdpa attention, frozen, greedy generation settings).
render      the chat prompt of one user message (no system message added by us; thinking off where the template has it).
name_span   token ids of a rendered prompt and the indices of the tokens that overlap the name in the user message.
stops       the token ids that end a reply (the tokenizer's eos and the model's own end-of-turn tokens).
middle      the middle layer used throughout: a quarter of the depth (layer 8 of 32, 9 of 36, 16 of 64); middle_of
            gives it from the model folder without loading the model.
base_run    the run folder of a model's base data (configs/base_runs.json): Pantheon name states, own answers, TIPI.
name_norms  the 5th and 95th percentiles of the input-embedding norms of the model's Pantheon name tokens: the range
            an edited key's tokens are kept in."""
import json
from pathlib import Path

from models import SUBJECTS, resolve


ROOT = Path(__file__).resolve().parents[1]
SENTINEL = ''


def path_of(model):
    """A subject key (tools/models.py) or a model folder."""
    return SUBJECTS.get(model, resolve(model))


def load(model, dtype='bfloat16'):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(path_of(model), local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(path_of(model), local_files_only=True, dtype=getattr(torch, dtype),
                                              attn_implementation='sdpa').to('cuda').eval().requires_grad_(False)
    lm.generation_config.temperature = None
    lm.generation_config.top_p = None
    lm.generation_config.top_k = None
    lm.generation_config.do_sample = False
    return tok, lm


def start(tok):
    """What stands before a name put in alone: the begin-of-text token, or, for a model without one (Qwen3, GLM-4), one
    line break as an empty slot, so the name is not at position 0 (2026-11-17, the user: "你在前面补一个空位就可以")."""
    return tok.bos_token or '\n'


def render(tok, content, generation_prompt=True):
    text = tok.apply_chat_template([dict(role='user', content=content)], tokenize=False,
                                   add_generation_prompt=generation_prompt, enable_thinking=False)
    if generation_prompt and text.endswith('<|assistant|>'):
        text += '\n'      # 2026-11-16: GLM-4 always opens its reply with a line break; without it a scored answer sits where the model never writes
    return text


def name_span(tok, rendered, name):
    """Token ids of the rendered prompt and the indices of the tokens overlapping the first `name` in the user
    message (searched from where the user message starts, so a system message cannot match)."""
    start = render(tok, SENTINEL).index(SENTINEL)
    begin = rendered.index(name, start)
    end = begin + len(name)
    encoded = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
    return encoded['input_ids'], [i for i, (a, b) in enumerate(encoded['offset_mapping']) if a < end and b > begin]


def stops(tok, lm):
    ids = lm.generation_config.eos_token_id
    ids = [ids] if isinstance(ids, int) else list(ids or [])
    return sorted({tok.eos_token_id, *ids} - {None})


def middle(config):
    """A quarter of the depth, as a hidden_states index."""
    return round(config.num_hidden_layers / 4)


def middle_of(model):
    config = json.loads((Path(path_of(model)) / 'config.json').read_text())
    return round(config.get('text_config', config)['num_hidden_layers'] / 4)


def name_norms(model):
    import numpy as np
    from safetensors import safe_open
    from transformers import AutoTokenizer
    folder = Path(path_of(model))
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    ids = sorted({i for p in json.loads((ROOT / 'data/pantheon_v1/people.json').read_text())
                  for i in tok.encode(' ' + p['name'], add_special_tokens=False)})
    index = json.loads((folder / 'model.safetensors.index.json').read_text())['weight_map']
    name = next(k for k in index if k.endswith('embed_tokens.weight'))
    with safe_open(str(folder / index[name]), framework='pt') as f:
        table = f.get_slice(name)
        norms = np.array([float(table[i:i + 1].float().norm()) for i in ids])
    return float(np.percentile(norms, 5)), float(np.percentile(norms, 95))


def base_run(model, kind):
    """Run folder of a model's base data: kind is 'states', 'believed' or 'tipi'."""
    runs = json.loads((ROOT / 'configs/base_runs.json').read_text())
    return ROOT / runs[model][kind]

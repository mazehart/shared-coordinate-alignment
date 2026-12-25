"""Full-string target scoring for the read5 LRE intervention.

Run from lre_six_20261223 with python -B read5/paired_score.py for the CPU test.
"""
from sca.layout import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
from collections import defaultdict
from pathlib import Path
import sys
import torch


@torch.no_grad()
def score(mt, layer, template, names, delta, values, batch=8):
    """Return CPU [pairs, values] summed continuation log probabilities.

    layer is one-based. A repeated name can receive a different update per row.
    Both official.py and read5/only_read.py set up src.functional on import.
    """
    from src import functional as F
    from sca.scoring import _forward

    model = mt.model
    if not 1 <= layer <= len(model.model.layers) or batch < 1:
        raise ValueError("invalid layer or batch size")
    if tuple(delta.shape) != (len(names), model.config.hidden_size):
        raise ValueError("one update per recipient is required")
    options = [mt.tokenizer.encode(' ' + val, add_special_tokens=False) for val in values]
    if not options or not all(options):
        raise ValueError("expected nonempty token sequences")
    dev = model.device
    first = torch.tensor([v[0] for v in options], device=dev)
    tails = [(j, torch.tensor(v, device=dev)) for j, v in enumerate(options) if len(v)>1]
    delta = delta.to(device=dev, dtype=torch.float32)
    groups = defaultdict(list)
    prompts = {}
    for i, name in enumerate(names):
        if name not in prompts:
            pos, x = F.find_subject_token_index(mt=mt, prompt=template.format(name), subject=name)
            prompts[name] = (x.input_ids[0], pos)
        ids, pos = prompts[name]
        groups[len(ids)].append((i, ids, pos))
    result = torch.empty((len(names), len(options)), device='cpu', dtype=torch.float32)
    for length in sorted(groups):
        rows = groups[length]
        for offset in range(0, len(rows), batch):
            idx, tokens, positions = zip(*rows[offset:offset+batch])
            ix = list(idx)
            pos = torch.tensor(positions, device=dev)
            # The hook is removed before candidate continuations are processed.
            _, obj, cache = _forward(model, torch.stack(tokens), pos, layer, delta[ix], cache=True)
            lp = model.lm_head(obj).float().log_softmax(-1).index_select(1, first)
            for j, v in tails:
                continuation = v[:-1].expand(len(ix), -1).contiguous()
                out = model.model(continuation, past_key_values=cache, use_cache=True)
                logp = model.lm_head(out.last_hidden_state).float().log_softmax(-1)
                lp[:, j] += logp.gather(-1, v[1:][None,:,None].expand(len(ix),-1,1)).sum((1,2))
                cache = out.past_key_values
                cache.crop(-(len(v)-1))
                del logp, out
            result[ix] = lp.cpu()
    if not torch.isfinite(result).all():
        raise FloatingPointError("non-finite candidate scores")
    return result


@torch.no_grad()
def _cpu_test():
    from sca.baselines.lre import adapter as official
    from transformers import BatchEncoding, LlamaConfig, LlamaForCausalLM

    class Tokenizer:
        def encode(self, text, add_special_tokens=False):
            # Encode a space and its following character as a single token.
            if text.startswith(' '):
                return [128+ord(text[1])] + list(map(ord, text[2:]))
            return list(map(ord, text))

        def __call__(self, text, **kwargs):
            return BatchEncoding(dict(input_ids=torch.tensor([self.encode(text)]),
                offset_mapping=torch.tensor([[(i,i+1) for i in range(len(text))]])))

    torch.manual_seed(3)
    model = LlamaForCausalLM(LlamaConfig(hidden_size=32, intermediate_size=64,
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
        vocab_size=256)).cpu().float().eval().requires_grad_(False)
    mt = official.MT(model, Tokenizer())
    names = ['Li','Anna','Li','Wu']
    template = 'Li: X\n{}:'
    values = ['A','B','BA','BCX','C']
    delta = torch.randn(len(names),32)
    layer = 2
    result = score(mt,layer,template,names,delta,values,batch=2)
    assert result.device.type=='cpu' and result.shape==(4,5)
    _, z = official.states(mt, layer-1, template, names)(delta)
    ref = mt.lm_head(z).log_softmax(-1)
    for j in (0,1,4):
        tid = mt.tokenizer.encode(' '+values[j])[0]
        torch.testing.assert_close(result[:,j], ref[:,tid], atol=1e-5, rtol=1e-5)
    # Independent full-sequence evaluation verifies the tails and cache resets.
    for i,n in enumerate(names):
        prompt = template.format(n)
        pos = prompt.rindex(n)+len(n)-1
        for j in (2,3):
            ids = mt.tokenizer.encode(prompt)
            v = mt.tokenizer.encode(' '+values[j])
            def edit(output):
                official.F.untuple(output)[0,pos] += delta[i]
                return output
            with official.bk.Trace(model, 'model.layers.1', edit_output=edit):
                hidden = model.model(torch.tensor([ids+v[:-1]]), use_cache=False).last_hidden_state
            logits = model.lm_head(hidden[0,-len(v):]).log_softmax(-1)
            expected = logits[torch.arange(len(v)),v].sum()
            torch.testing.assert_close(result[i,j], expected, atol=1e-5, rtol=1e-5)
    print("CPU first-token and full-string parity passed")


if __name__=='__main__':
    _cpu_test()

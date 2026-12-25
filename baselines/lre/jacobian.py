"""Full local Jacobian and intercept, one LRE reference prompt at a time."""
from common.paths import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


@torch.enable_grad()
def compute(model, ids, pos, layer, chunk):
    """Return J[out,in] and b = z - J @ h on the model device, without scaling.

    h is the last subject token after block layer (one-based). z is the
    normalized final state at the last context token, before LM projection.
    Average both tensors separately over the reference prompts.
    """
    backbone = model.model
    if ids.ndim != 2 or ids.shape[0] != 1 or not 0 <= pos < ids.shape[1]:
        raise ValueError("expected an unpadded [1,S] prompt and a valid token position")
    if not 1 <= layer <= len(backbone.layers) or chunk < 1:
        raise ValueError("invalid one-based layer or VJP chunk size")
    if model.training or torch.is_inference_mode_enabled():
        raise ValueError("use eval() outside inference_mode()")
    subject = None

    def replace_token(module, inputs, output):
        nonlocal subject
        h = (output[0] if isinstance(output, tuple) else output).detach()
        if h.dtype != torch.float32:
            raise TypeError("load a float32 model without autocast")
        subject = h[0, pos].clone().requires_grad_()
        changed = torch.cat((h[:, :pos], subject[None, None], h[:, pos+1:]), dim=1)
        return (changed, *output[1:]) if isinstance(output, tuple) else changed

    # Math attention decomposes the backward into vmap-compatible operations.
    # One forward graph per prompt, with no parameter gradients accumulated.
    with sdpa_kernel(SDPBackend.MATH):
        handle = backbone.layers[layer-1].register_forward_hook(replace_token)
        try:
            z = backbone(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state[0, -1]
        finally:
            handle.remove()
        if subject is None or not subject.requires_grad or not z.requires_grad:
            raise RuntimeError("subject intervention not connected to the answer")
        d = z.numel()
        J = z.new_empty((d, subject.numel()))
        for a in range(0, d, chunk):
            end = min(d, a + chunk)
            basis = z.new_zeros((end-a, d))
            basis[:, a:end].fill_diagonal_(1)
            (J[a:end],) = torch.autograd.grad(z, subject, grad_outputs=basis,
                                                is_grads_batched=True, retain_graph=end < d)
    b = z.detach() - J @ subject.detach()
    if not torch.isfinite(b).all():
        raise FloatingPointError("non-finite Jacobian or intercept")
    return J, b

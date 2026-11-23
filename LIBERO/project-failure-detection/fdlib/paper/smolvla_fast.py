"""Optional exact-operation CUDA replay for the pinned, synchronous SmolVLA model.

The adapter always calls SmolVLM.embed_image with patch_attention_mask=None. Its
vision module therefore creates a full patch mask. Position IDs depend only on
image shape; record the official implementation's IDs once and reuse those IDs.
No image features, model outputs, or random action samples are shared or reused.
"""
from types import MethodType
from contextlib import contextmanager


@contextmanager
def static_cuda_constants():
    """Materialize Python-literal constants during warmup, before CUDA capture."""
    import torch
    original, tensors = torch.tensor, {}

    def tensor(data, **kwargs):
        device = kwargs.get("device")
        if device is None or torch.device(device).type != "cuda" or torch.is_tensor(data):
            return original(data, **kwargs)
        if not isinstance(data, (bool, int, float, list, tuple)):
            return original(data, **kwargs)
        key = (repr(data), tuple(sorted((k, str(v)) for k, v in kwargs.items())))
        if key not in tensors:
            tensors[key] = original(data, **kwargs)
        return tensors[key]

    torch.tensor = tensor
    try:
        yield tensors
    finally:
        torch.tensor = original


def cache_full_mask_positions(inner):
    import torch
    vision = inner.model.vlm_with_expert.get_vlm_model().vision_model
    original_vision = vision.forward
    full_masks = {}

    def vision_forward(module, pixel_values, patch_attention_mask=None, **kwargs):
        if patch_attention_mask is None:
            shape = (pixel_values.shape[0], pixel_values.shape[2] // module.patch_size,
                     pixel_values.shape[3] // module.patch_size)
            key = (shape, pixel_values.device)
            if key not in full_masks:
                full_masks[key] = torch.ones(shape, dtype=torch.bool, device=pixel_values.device)
            patch_attention_mask = full_masks[key]
        return original_vision(pixel_values, patch_attention_mask=patch_attention_mask, **kwargs)

    vision.forward = MethodType(vision_forward, vision)
    embeddings = vision.embeddings
    original = embeddings.forward
    positions = {}

    def forward(module, pixel_values, patch_attention_mask):
        if patch_attention_mask.data_ptr() not in {mask.data_ptr() for mask in full_masks.values()}:
            return original(pixel_values, patch_attention_mask)
        key = (tuple(pixel_values.shape), pixel_values.dtype, pixel_values.device,
               tuple(patch_attention_mask.shape))
        if key not in positions:
            # This path is warmed up before CUDA capture; reuse the exact official
            # indices, including its floating-point bucket boundary convention.
            captured = []
            hook = module.position_embedding.register_forward_pre_hook(
                lambda _module, args: captured.append(args[0].detach().clone()))
            try:
                result = original(pixel_values, patch_attention_mask)
            finally:
                hook.remove()
            positions[key] = captured[0]
            return result
        patches = module.patch_embedding(pixel_values)
        return patches.flatten(2).transpose(1, 2) + module.position_embedding(positions[key])

    embeddings.forward = MethodType(forward, embeddings)
    return original


class CudaChunkReplay:
    """Replay the same model kernels with fresh observations and supplied noise."""

    def __init__(self, inner):
        self.inner = inner
        self.graph = None
        self.key = None
        cache_full_mask_positions(inner)

    def __call__(self, batch, noise):
        import torch
        key = tuple((k, tuple(v.shape), v.dtype, v.device) for k, v in batch.items()
                    if torch.is_tensor(v)) + (("noise", tuple(noise.shape), noise.dtype, noise.device),)
        with torch.no_grad(), torch.cuda.device(noise.device):
            if key != self.key:
                self.graph = None
                self.batch = {k: v.clone() if torch.is_tensor(v) else v for k, v in batch.items()}
                self.noise = noise.clone()
                stream = torch.cuda.Stream(device=noise.device)
                stream.wait_stream(torch.cuda.current_stream())
                with static_cuda_constants() as constants:
                    self.constants = constants
                    with torch.cuda.stream(stream):
                        for _ in range(3):
                            self.inner.predict_action_chunk(dict(self.batch), noise=self.noise)
                    torch.cuda.current_stream().wait_stream(stream)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        self.output = self.inner.predict_action_chunk(dict(self.batch), noise=self.noise)
                self.graph, self.key = graph, key
            for name, value in batch.items():
                if torch.is_tensor(value):
                    self.batch[name].copy_(value)
            self.noise.copy_(noise)
            self.graph.replay()
            return self.output

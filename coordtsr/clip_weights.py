"""Strict CLIP text-weight loading with one verified upstream buffer migration."""
import torch


def load_text_tower(model, full_state):
    state = {k[len('text.'):]: v for k, v in full_state.items() if k.startswith('text.')}
    if not state:
        raise ValueError('No CLIP text weights found')
    key = 'transformer.embeddings.position_ids'
    migrated = None
    # OpenCLIP 2.23 load_checkpoint handles this transformers>=4.31 change.
    # Verify the old buffer against the generated buffer before excluding it;
    # learned weights are still loaded strictly, with no missing-key fallback.
    if key in state and key not in model.state_dict():
        if not torch.equal(state[key].cpu(), model.get_buffer(key).cpu()):
            raise ValueError('Legacy position buffer differs from model positions')
        state.pop(key)
        migrated = key
    model.load_state_dict(state, strict=True)
    return migrated

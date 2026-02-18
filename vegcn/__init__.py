from .test_gcn_v import test_gcn_v

__all__ = ['build_handler']


def build_handler(phase, model_type):
    if phase == 'test':
        return test_gcn_v
    raise ValueError(f'Unsupported phase: {phase}')

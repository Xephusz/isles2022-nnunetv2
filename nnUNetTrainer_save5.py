"""
Custom nnU-Net trainers that write checkpoint_latest every 5 epochs (the default trainer does it every 50),
so a crash / Colab disconnect costs minutes, not hours.

Available names:  nnUNetTrainer_<N>epochs_save5   for N in 50, 100, 150, 200, 250, 300, 400, 500, 750, 1000
(need another N?  add it to EPOCH_OPTIONS below and run  python install_trainer.py  again)

Install with:  python install_trainer.py
"""
import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

EPOCH_OPTIONS = (50, 100, 150, 200, 250, 300, 400, 500, 750, 1000)


def _make_trainer(n_epochs: int):
    class _SaveEvery5Trainer(nnUNetTrainer):
        # the explicit signature is required: nnU-Net stores the __init__ arguments in every checkpoint
        def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                     device: torch.device = torch.device('cuda')):
            super().__init__(plans, configuration, fold, dataset_json, device)
            self.num_epochs = n_epochs
            self.save_every = 5

    name = f"nnUNetTrainer_{n_epochs}epochs_save5"
    _SaveEvery5Trainer.__name__ = _SaveEvery5Trainer.__qualname__ = name
    _SaveEvery5Trainer.__module__ = __name__
    return name, _SaveEvery5Trainer


for _n in EPOCH_OPTIONS:
    _name, _cls = _make_trainer(_n)
    globals()[_name] = _cls

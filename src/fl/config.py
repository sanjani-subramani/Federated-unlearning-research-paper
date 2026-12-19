from dataclasses import dataclass, asdict


@dataclass
class FLConfig:
    dataset: str = "femnist"
    num_rounds: int = 5
    num_clients: int = 5
    frac_selected: float = 1.0
    local_epochs: int = 1
    lr: float = 0.05
    batch_size: int = 32
    seed: int = 42
    alpha: float = None          # Dirichlet alpha for cifar10 / fmnist
    checkpoint_dir: str = "checkpoints"
    tag: str = ""

    def as_dict(self):
        return asdict(self)

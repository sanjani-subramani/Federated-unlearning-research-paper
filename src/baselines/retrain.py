from .fedavg import run_fedavg


def run_retrain(config, forget_client_ids, world=None):
    """Gold standard: FedAvg from scratch with the forgotten clients removed from the pool entirely."""
    return run_fedavg(config, exclude_client_ids=tuple(forget_client_ids), world=world, name="retrain")

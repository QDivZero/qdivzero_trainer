import os

from qdivzero_trainer import TrainingClient


def connect():
    return TrainingClient(
        base_url=os.environ["QDIVZERO_TRAINER_URL"],
        token=os.environ["QDIVZERO_TRAINER_TOKEN"],
        base_model=os.environ["QDIVZERO_BASE_MODEL"],
    )

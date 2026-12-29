import json
from copy import deepcopy
from pathlib import Path


LOG_ROOT = Path("logs/hyperparameter")


def output_path(*parts):
    """Keep new experiment outputs separate from earlier runs under logs/."""
    path = LOG_ROOT.joinpath(*parts)
    if not path.resolve().is_relative_to(LOG_ROOT.absolute()):
        raise ValueError(f"Output path must stay under {LOG_ROOT}: {path}")
    return path


class Config:

    DEFAULT_CONFIG = {
        "wandb_project": "ChemGLaM",
        "experiment_name": "demo",
        "cache_dir": "demo",
        "learning_rate": 0.001,
        "protein_model_name": "facebook/esm2_t36_3B_UR50D",
        "canonicalize_smiles": True,
        "num_target_encoders_tuned": 0,
        "featurization_type": "token",
        "lora_alpha": 32,
        "lora_dropout": 0.1,
        "dropout": 0.1,
        "lora_r": 4,
        "mlp_num_layers": 2,
        "dataset_csv_path": "data/demo_dataset.csv",
        "protein_sequence_column": "target_sequence",
        "target_id_column": "target_id",
        "drug_smiles_column": "smiles",
        "target_columns": ["IC50"],
        "train_ratio":0.9,
        "val_ratio": 0.1,
        "batch_size": 32,
        "num_workers": 4,
        "num_epochs": 10,
        "num_gpus": 1,
        "num_classes": 1,
        "seed": 42,
        "task_type": "classification",
        "evidential": False,
        "save_attention_weight": False,
        "deterministic_eval": False,
        }

    def __init__(self, json_file):
        self.__dict__ = deepcopy(self.DEFAULT_CONFIG)
        with open(json_file, encoding="utf-8") as f:
            self.__dict__.update(json.load(f))

    @property
    def log_dir(self):
        return output_path(self.experiment_name)

    @property
    def optuna_dir(self):
        return output_path("optuna", self.experiment_name)

    # value = config['param1'] とかで取得できるようにする
    def __getitem__(self, key):
        return self.__dict__[key]

    # config.param1 とかで取得できるようにする
    def __getattr__(self, key):
        # Allow pickle special methods to work properly
        if key.startswith('__') and key.endswith('__'):
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{key}'")
        return self.__dict__[key]

    # 'key' in config で存在確認できるようにする
    def __contains__(self, key):
        return key in self.__dict__

    # configの状態を確認できるようにする
    def __str__(self):
        output = "========config========\n"
        for key, value in self.__dict__.items():
            output += f"{key}: {value}\n"
        output += "======================"
        return output
    
    def to_dict(self):
        return self.__dict__

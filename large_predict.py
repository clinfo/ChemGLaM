# Fine-tuning ChemGLaM
import argparse
import json
import pandas as pd
import torch
import lightning as L
from torch.nn import functional as F
from torch.utils.data import DataLoader
from datetime import timedelta
from lightning.pytorch.strategies import DDPStrategy
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
from lightning import seed_everything
import gc
import os
import torch.multiprocessing as mp
from typing import List

from chemglam.model.chemglam import ChemGLaM
from chemglam.data.datamodule import DTIDataModule
from chemglam.utils.config import Config, output_path

import torch
torch.set_float32_matmul_precision('medium')


def predict(config, model=None, gpu_id=None):
    print(config)
    seed_everything(config.seed, workers=True)

    log_dir = config.log_dir
    if (log_dir / "prediction.csv").exists():
        print(f"Prediction already exists for {config.experiment_name}")
        return
    log_dir.mkdir(parents=True, exist_ok=True)

    if model is None:
        model = ChemGLaM.load_from_checkpoint(config.checkpoint_path, config=config)

    # Set specific GPU if provided
    if gpu_id is not None:
        torch.cuda.set_device(gpu_id)

    datamodule = DTIDataModule(config)

    trainer = L.Trainer(
        enable_progress_bar=True,
        accelerator="gpu",
        gradient_clip_val=None,
        default_root_dir=log_dir,
        devices=1,  # Always use 1 device since CUDA_VISIBLE_DEVICES controls which GPU
        )
    
    datamodule.prepare_data()
    if config.target_columns is not None:
        trainer.test(model, datamodule=datamodule, verbose=True)
    result = trainer.predict(model, datamodule=datamodule)
    
    
    predictions = []
    attention_weights = [] if config.save_attention_weight else None
    for res in result:
        predictions.append(res[0].detach())
        if config.save_attention_weight:
            weights = res[1]
            for i in range(weights.size(0)):
                attention_weights.append(weights[i, :, :].detach().clone())
                
    def sigmoid(x):
        return 1 / (1 + torch.exp(-x))
        
    predictions = torch.cat(predictions, dim=0)
    
    if config.task_type == "classification" and not config.evidential:
        if config.num_classes == 1:
            predictions = sigmoid(predictions)
        else:
            predictions = F.softmax(predictions, dim=1)
    elif config.task_type == "classification" and config.evidential:
        evidence = F.softplus(predictions)
        alpha = evidence + 1 
        
        uncertainty = 2 / torch.sum(alpha, dim=1, keepdim=True)
        
        predictions = alpha / torch.sum(alpha, dim=1, keepdim=True)
        predictions = predictions[:, 1]
        
    if config.save_attention_weight:
        torch.save(attention_weights, log_dir / "attention_weights.pt")
    
    df_pred = pd.DataFrame(predictions.cpu().numpy(), columns=["pred"])
    if config.task_type == "classification" and config.evidential:
        df_pred["uncertainty"] = uncertainty.cpu().numpy()
    
    if config.target_columns is not None:
        df_pred[config.target_columns] = datamodule.dataset.df[config.target_columns].values
    df_pred.to_csv(log_dir / "prediction.csv", index=False)
    
    # Clean up references immediately in proper order
    del predictions, df_pred
    if attention_weights is not None:
        del attention_weights
    del result
    del trainer
    del datamodule
    torch.cuda.empty_cache()
    gc.collect()


def process_gpu_worker(gpu_id: int, task_queue: mp.Queue, config_path: str, split_id: str):
    """Worker process that pulls proteins from queue and processes them on a specific GPU"""
    # Set the GPU for this process
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    torch.cuda.set_device(0)  # After setting CUDA_VISIBLE_DEVICES, use device 0

    # Load config and model for this GPU
    base_config = Config(config_path)
    print(f"GPU {gpu_id}: Loading model from {base_config.checkpoint_path}")
    model = ChemGLaM.load_from_checkpoint(base_config.checkpoint_path, config=base_config)
    model.eval()
    model = model.to('cuda:0')  # Use device 0 after CUDA_VISIBLE_DEVICES is set
    print(f"GPU {gpu_id}: Model loaded successfully, ready to process proteins")

    processed_count = 0
    for uniprot_id in iter(task_queue.get, None):
        try:
            config = Config(config_path)
            config.experiment_name = f"{config.experiment_name}/split_{split_id}/{uniprot_id}"
            config.dataset_csv_path = f"local_data/large_cpi/split_{split_id}/{uniprot_id}.csv"
            config.cache_dir = f"{config.cache_dir}/split_{split_id}/{uniprot_id}"

            print(f"GPU {gpu_id}: Processing {uniprot_id} (#{processed_count + 1})")
            predict(config, model, 0)  # Use device 0 after CUDA_VISIBLE_DEVICES is set
            processed_count += 1

            del config
            torch.cuda.empty_cache()
            gc.collect()

        except Exception as exc:
            raise RuntimeError(f"GPU {gpu_id} failed on {uniprot_id}") from exc

    del model
    torch.cuda.empty_cache()
    gc.collect()
    print(f"GPU {gpu_id}: Finished processing {processed_count} proteins")


def main():
    args = argparse.ArgumentParser()
    args.add_argument("-c", "--config", type=str, default="./config/config_demo.json")
    args.add_argument("-i", "--split_id", type=str, default=0)
    args.add_argument("-n", "--num_gpus", type=int, default=None,
                      help="Number of GPUs to use (default: all available)")
    args = args.parse_args()

    with open(f"local_data/large_cpi/split_{args.split_id}/protein_entry.txt", "r") as f:
        uniprot_ids = f.read().splitlines()

    # Determine number of GPUs to use
    num_gpus = args.num_gpus if args.num_gpus is not None else torch.cuda.device_count()
    num_gpus = min(num_gpus, torch.cuda.device_count())

    if num_gpus <= 1:
        # Fall back to single GPU processing
        print("Using single GPU mode")
        base_config = Config(args.config)
        print(f"Loading model from {base_config.checkpoint_path}")
        model = ChemGLaM.load_from_checkpoint(base_config.checkpoint_path, config=base_config)
        model.eval()
        print(f"Model loaded successfully")

        for uniprot_id in uniprot_ids:
            config = Config(args.config)
            config.experiment_name = f"{config.experiment_name}/split_{args.split_id}/{uniprot_id}"
            config.dataset_csv_path = f"local_data/large_cpi/split_{args.split_id}/{uniprot_id}.csv"
            config.cache_dir = f"{config.cache_dir}/split_{args.split_id}/{uniprot_id}"
            predict(config, model)

            del config
            torch.cuda.empty_cache()
            gc.collect()

        del model
        torch.cuda.empty_cache()
        gc.collect()
    else:
        # Multi-GPU processing with dynamic task distribution
        print(f"Using {num_gpus} GPUs for parallel processing")
        print(f"Total proteins to process: {len(uniprot_ids)}")

        # Filter out already processed proteins
        base_config = Config(args.config)
        unprocessed_ids = []
        for uniprot_id in uniprot_ids:
            pred_path = output_path(
                base_config.experiment_name, f"split_{args.split_id}", uniprot_id, "prediction.csv"
            )
            if not pred_path.exists():
                unprocessed_ids.append(uniprot_id)

        if len(unprocessed_ids) == 0:
            print("All proteins already processed!")
            return

        print(f"Proteins remaining to process: {len(unprocessed_ids)}")
        print(f"Each GPU will process proteins dynamically from the queue")

        # Create a queue and add all proteins to it
        ctx = mp.get_context("spawn")
        task_queue = ctx.Queue()
        for uniprot_id in unprocessed_ids:
            task_queue.put(uniprot_id)

        # Add poison pills to stop workers (one per GPU)
        for _ in range(num_gpus):
            task_queue.put(None)

        # Create worker processes for each GPU
        processes = []
        for gpu_id in range(num_gpus):
            p = ctx.Process(target=process_gpu_worker,
                            args=(gpu_id, task_queue, args.config, args.split_id))
            p.start()
            processes.append(p)

        # Wait for all processes to complete
        for p in processes:
            p.join()

        failures = [(p.pid, p.exitcode) for p in processes if p.exitcode != 0]
        if failures:
            # With no consumers, the queue feeder could block on pending tasks.
            task_queue.cancel_join_thread()
            task_queue.close()
            raise RuntimeError(f"GPU workers failed (pid, exitcode): {failures}")

        task_queue.close()
        task_queue.join_thread()
        print("All GPUs finished processing")


if __name__ == "__main__":
    main()

import os
import yaml
import json
import torchaudio
import torch

def read_audio_file(file_path: str) -> tuple[torch.Tensor, int]:
    waveform, sr = torchaudio.load(file_path)
    return waveform, sr

def downsample_audio(waveform: torch.Tensor, 
                     orig_sr: int, 
                     target_sr: int = 16000, 
                     resampling_method: str = "sinc_interp_kaiser", 
                     lowpass_filter_width: int = 128
                     ) -> torch.Tensor:
    if orig_sr == target_sr:
        return waveform
    resampler = torchaudio.transforms.Resample(orig_freq=orig_sr, 
                                               new_freq=target_sr, 
                                               resampling_method=resampling_method, 
                                               lowpass_filter_width=lowpass_filter_width)
    return resampler(waveform)

def process_audio_file(file_path, 
                       target_sr: int = 16000, 
                       resampling_method: str = "sinc_interp_kaiser", 
                       lowpass_filter_width: int = 128
                       ) -> tuple[torch.Tensor, int]:
    waveform, sr = read_audio_file(file_path)
    waveform = downsample_audio(waveform, sr, target_sr, resampling_method, lowpass_filter_width)
    return waveform, target_sr

def move_file(src_folder: str, dest_folder: str, file_name: str) -> None:
    src_path = os.path.join(src_folder, file_name)
    dest_path = os.path.join(dest_folder, file_name)
    os.rename(src_path, dest_path)
    
def save_audio_file(file_path: str, waveform: torch.Tensor, sr: int = 16000) -> None:
    torchaudio.save(file_path, waveform, sr)
    
def load_config(path: str):
    if path.endswith(".yaml") or path.endswith(".yml"):
        with open(path, "r") as f:
            return yaml.safe_load(f)
    elif path.endswith(".json"):
        with open(path, "r") as f:
            return json.load(f)
    else:
        raise ValueError("Config file must be .yaml, .yml, or .json")
    
def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False

def save_checkpoint(path: str,
                    model: torch.nn.Module,
                    optimizer: torch.optim.Optimizer | None = None,
                    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
                    scaler: torch.amp.grad_scaler.GradScaler | None = None,
                    epoch: int | None = None,
                    val_loss: float | None = None
                    ) -> None:

    checkpoint = dict()
    
    checkpoint["model_state"] =  model.state_dict()

    if optimizer is not None:
        checkpoint["optimizer_state"] = optimizer.state_dict()

    if scaler is not None:
        checkpoint["scaler_state"] = scaler.state_dict()

    if scheduler is not None:
        checkpoint["scheduler_state"] = scheduler.state_dict()
        
    if epoch is not None:
        checkpoint["epoch"] = epoch

    if val_loss is not None:
        checkpoint["val_loss"] = val_loss

    torch.save(checkpoint, path)
    
def load_checkpoint(path: str, 
                    model: torch.nn.Module, 
                    optimizer: torch.optim.Optimizer | None,
                    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
                    scaler: torch.amp.grad_scaler.GradScaler | None,
                    device: str
                    ) -> dict:
    
    checkpoint = torch.load(path, map_location=device)
    
    model.load_state_dict(checkpoint["model_state"])
    
    if optimizer is not None and "optimizer_state" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state"])

    if scheduler is not None and "scheduler_state" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        
    if scaler is not None and "scaler_state" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state"])
        
    return {
        "epoch": checkpoint.get("epoch", 0),
        "val_loss": checkpoint.get("val_loss", None)
    }
    
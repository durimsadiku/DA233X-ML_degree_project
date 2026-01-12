import os
import yaml
import json
import torchaudio
import torch

def read_audio_file(file_path: str):
    waveform, sr = torchaudio.load(file_path)
    return waveform, sr

def downsample_audio(waveform: torch.Tensor, orig_sr: int, target_sr: int = 16000, resampling_method: str = "sinc_interp_kaiser", lowpass_filter_width: int = 128):
    if orig_sr == target_sr:
        return waveform
    resampler = torchaudio.transforms.Resample(orig_freq=orig_sr, 
                                               new_freq=target_sr, 
                                               resampling_method=resampling_method, 
                                               lowpass_filter_width=lowpass_filter_width)
    return resampler(waveform)

def process_audio_file(file_path, target_sr: int = 16000, resampling_method: str = "sinc_interp_kaiser", lowpass_filter_width: int = 128):
    waveform, sr = read_audio_file(file_path)
    waveform = downsample_audio(waveform, sr, target_sr, resampling_method, lowpass_filter_width)
    return waveform, target_sr

def move_file(src_folder: str, dest_folder: str, file_name: str):
    src_path = os.path.join(src_folder, file_name)
    dest_path = os.path.join(dest_folder, file_name)
    os.rename(src_path, dest_path)
    
def save_audio_file(file_path: str, waveform: torch.Tensor, sr: int = 16000):
    torchaudio.save(file_path, waveform, sr)
    
def load_config(path):
    if path.endswith(".yaml") or path.endswith(".yml"):
        with open(path, "r") as f:
            return yaml.safe_load(f)
    elif path.endswith(".json"):
        with open(path, "r") as f:
            return json.load(f)
    else:
        raise ValueError("Config file must be .yaml, .yml, or .json")
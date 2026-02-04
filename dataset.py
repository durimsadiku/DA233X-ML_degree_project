from torch.utils.data import Dataset
import torch
from utils import read_audio_file
import os
from signal_processing import extract_magnitude_phase
from torchaudio.transforms import Spectrogram
import random

class CustomAudioDataset(Dataset):
    def __init__(self, 
                noisy_path: str,
                clean_path: str, 
                sr: int = 16000,
                load_all_files: bool = False,
                segment_waveforms: bool = True,
                segment_size: int = 42956
                ) -> None:
        
        self.noisy_path = noisy_path
        self.clean_path = clean_path
        
        self.audio_files = os.listdir(clean_path)
        self.sr = sr
        self.load_all_files = load_all_files
        
        if load_all_files:
            self.noisy_wavs = [read_audio_file(os.path.join(self.noisy_path, filename))[0] for filename in self.audio_files]
            self.clean_wavs = [read_audio_file(os.path.join(self.clean_path, filename))[0] for filename in self.audio_files]
        
        self.segment_waveforms = segment_waveforms
        self.segment_size = segment_size
    
    def __len__(self) -> int:
        return len(self.audio_files)
    
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        file_name = self.audio_files[idx]
        
        noisy_file_path = os.path.join(self.noisy_path, file_name)
        clean_file_path = os.path.join(self.clean_path, file_name)
        
        if self.load_all_files:
            noisy_waveform = self.noisy_wavs[idx]
            clean_waveform = self.clean_wavs[idx]
        else:  
            noisy_waveform, noisy_sr = read_audio_file(noisy_file_path)
            clean_waveform, clean_sr = read_audio_file(clean_file_path)
        
            if noisy_sr != self.sr or clean_sr != self.sr:
                raise ValueError(f"Sampling rate mismatch: expected {self.sr}, clean SR = {clean_sr}, noisy SR =  {noisy_sr}")
        
        length = min(noisy_waveform.size(1), clean_waveform.size(1))
        noisy_waveform, clean_waveform = noisy_waveform[:, :length], clean_waveform[:, :length]
        
        norm_factor = torch.sqrt(noisy_waveform.size(1) / torch.sum(noisy_waveform**2))
        noisy_waveform, clean_waveform = noisy_waveform * norm_factor, clean_waveform * norm_factor
        
        if self.segment_waveforms:
            if noisy_waveform.size(1) > self.segment_size:
                    max_audio_start = noisy_waveform.size(1) - self.segment_size
                    audio_start = random.randint(0, max_audio_start)
                    noisy_waveform = noisy_waveform[:, audio_start: audio_start+self.segment_size]
                    clean_waveform = clean_waveform[:, audio_start: audio_start+self.segment_size]
                    length = self.segment_size
            else:
                length = noisy_waveform.shape[-1]
                noisy_waveform = torch.nn.functional.pad(noisy_waveform, (0, self.segment_size - noisy_waveform.size(1)), 'constant')
                clean_waveform = torch.nn.functional.pad(clean_waveform, (0, self.segment_size - clean_waveform.size(1)), 'constant')
        else:
            length = noisy_waveform.shape[-1]
        return noisy_waveform, clean_waveform, length

def training_collate_fn(batch: tuple[list[torch.Tensor], list[torch.Tensor], list[int]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    noisy_batch, clean_batch, lengths_batch = zip(*batch)
    #lengths_batch = [waveform.shape[-1] for waveform in clean_batch]

    noisy_batch = torch.nn.utils.rnn.pad_sequence(noisy_batch, batch_first=True, padding_value=0.0)
    clean_batch = torch.nn.utils.rnn.pad_sequence(clean_batch, batch_first=True, padding_value=0.0)
    
    lengths_batch = torch.tensor(lengths_batch)
    
    return noisy_batch, clean_batch,  lengths_batch


def custom_collate_fn(batch,
                    stft_transform: Spectrogram, 
                    feature_transform
                    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # First version of collate_fn before feature transforms and normalization was moved to the training loop
    noisy_batch, clean_batch, lengths_batch = [], [], []
    
    for items in batch:
        noisy_waveform, clean_waveform, _ = items
        
        noisy_feature, clean_feature = stft_transform(noisy_waveform), stft_transform(clean_waveform)
        
        noisy_feature, clean_feature = noisy_feature.squeeze(0), clean_feature.squeeze(0)
        
        lengths_batch.append(noisy_feature.size(-1))
        noisy_batch.append(noisy_feature.transpose(-1, -2))
        clean_batch.append(clean_feature.transpose(-1, -2))
        
    noisy_batch = torch.nn.utils.rnn.pad_sequence(noisy_batch, batch_first=True, padding_value=0.0).transpose(-1, -2).unsqueeze(1)
    clean_batch = torch.nn.utils.rnn.pad_sequence(clean_batch, batch_first=True, padding_value=0.0).transpose(-1, -2).unsqueeze(1)
    
    lengths_batch = torch.tensor(lengths_batch)
    
    if feature_transform is not None:
        noisy_batch = feature_transform(noisy_batch)
        clean_batch = feature_transform(clean_batch)
    
    return noisy_batch, clean_batch, lengths_batch
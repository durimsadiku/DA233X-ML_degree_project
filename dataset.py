from torch.utils.data import Dataset
import torch
from utils import read_audio_file
import os
from signal_processing import extract_magnitude_phase
from torchaudio.transforms import Spectrogram

class CustomAudioDataset(Dataset):
    def __init__(self, 
                noisy_path: str,
                clean_path: str, 
                sr: int = 16000,
                reconstruct_signals: bool = False) -> None:
        
        self.noisy_path = noisy_path
        self.clean_path = clean_path
        
        self.audio_files = os.listdir(clean_path)
        
        self.sr = sr
        
        self.reconstruct_signals = reconstruct_signals
    
    def __len__(self) -> int:
        return len(self.audio_files)
    
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        file_name = self.audio_files[idx]
        
        noisy_file_path = os.path.join(self.noisy_path, file_name)
        clean_file_path = os.path.join(self.clean_path, file_name)
        
        noisy_waveform, noisy_sr = read_audio_file(noisy_file_path)
        clean_waveform, clean_sr = read_audio_file(clean_file_path)
        
        
        if noisy_sr != self.sr or clean_sr != self.sr:
            raise ValueError(f"Sampling rate mismatch: expected {self.sr}, clean SR = {clean_sr}, noisy SR =  {noisy_sr}")
        
        length = min(noisy_waveform.size(1), clean_waveform.size(1))
        noisy_waveform, clean_waveform = noisy_waveform[:, :length], clean_waveform[:, :length]
        
        norm_factor = torch.sqrt(noisy_waveform.size(1) / torch.sum(noisy_waveform**2))
        
        noisy_waveform, clean_waveform = noisy_waveform * norm_factor, clean_waveform * norm_factor
        
        if self.reconstruct_signals:
            return noisy_waveform.squeeze(0), clean_waveform.squeeze(0), norm_factor, file_name
        else:
            return noisy_waveform.squeeze(0), clean_waveform.squeeze(0)

def custom_collate_fn(batch: tuple[list[torch.Tensor], list[torch.Tensor]] | \
                             tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[str]],
                             stft_transform: Spectrogram, 
                             feature_transforms, feature_scaler, reconstruct_signal: bool = False) -> \
                                tuple[torch.Tensor, torch.Tensor, torch.Tensor] | \
                                tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[str]]:
    # First version of collate_fn before feature transforms and normalization was moved to the training loop
    noisy_batch, clean_batch, lengths_batch = [], [], []
    noisy_phase_batch, clean_phase_batch, norm_factors, file_names = [], [], [], []
    
    for item in batch:
        if reconstruct_signal:
            noisy_waveform, clean_waveform, norm_factor, file_name = item
            norm_factors.append(norm_factor)
            file_names.append(file_name)
        else:
            noisy_waveform, clean_waveform = item
        
        noisy_complex, clean_complex = stft_transform(noisy_waveform), stft_transform(clean_waveform)
        
        noisy_feature, noisy_phase = extract_magnitude_phase(noisy_complex)
        clean_feature, clean_phase = extract_magnitude_phase(clean_complex)
        lengths_batch.append(clean_feature.size(-1))
        
        noisy_batch.append(noisy_feature.transpose(-1, -2))
        clean_batch.append(clean_feature.transpose(-1, -2))

        noisy_phase_batch.append(noisy_phase)
        clean_phase_batch.append(clean_phase)
        
        
    noisy_batch = torch.nn.utils.rnn.pad_sequence(noisy_batch, batch_first=True, padding_value=0.0).transpose(-1, -2).unsqueeze(1)
    clean_batch = torch.nn.utils.rnn.pad_sequence(clean_batch, batch_first=True, padding_value=0.0).transpose(-1, -2).unsqueeze(1)
    
    lengths_batch = torch.tensor(lengths_batch)
    
    if feature_transforms is not None:
        noisy_batch = feature_transforms(noisy_batch)
        clean_batch = feature_transforms(clean_batch)
        
        
    if feature_scaler is not None:
        noisy_batch = feature_scaler.transform(noisy_batch)
        clean_batch = feature_scaler.transform(clean_batch)
        
    
    if reconstruct_signal:
        return  noisy_batch, clean_batch, lengths_batch, clean_phase_batch, noisy_phase_batch, norm_factors, file_names
    else:
        return noisy_batch, clean_batch, lengths_batch
    

def training_collate_fn(batch: tuple[list[torch.Tensor], list[torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    noisy_batch, clean_batch = zip(*batch)
    lengths_batch = [waveform.shape[-1] for waveform in clean_batch]

    noisy_batch = torch.nn.utils.rnn.pad_sequence(noisy_batch, batch_first=True, padding_value=0.0)
    clean_batch = torch.nn.utils.rnn.pad_sequence(clean_batch, batch_first=True, padding_value=0.0)
    

    lengths_batch = torch.tensor(lengths_batch)
    
    return noisy_batch.unsqueeze(1), clean_batch.unsqueeze(1),  lengths_batch
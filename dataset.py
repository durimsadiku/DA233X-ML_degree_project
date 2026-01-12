from torch.utils.data import Dataset
import torch
from utils import read_audio_file
import os
from signal_processing import extract_magnitude_phase
from torchaudio.transforms import Spectrogram

class CustomAudioDataset(Dataset):
    def __init__(self, clean_path: str, 
                 noisy_path: str, 
                 sr: int = 16000,
                 reconstruct_signals: bool = False) -> None:
        
        self.clean_path = clean_path
        self.noisy_path = noisy_path
        self.audio_files = os.listdir(clean_path)
        
        self.sr = sr
        
        self.reconstruct_signals = reconstruct_signals
    
    def __len__(self) -> int:
        return len(self.audio_files)
    
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        file_name = self.audio_files[idx]
        
        clean_file_path = os.path.join(self.clean_path, file_name)
        noisy_file_path = os.path.join(self.noisy_path, file_name)
        
        clean_waveform, clean_sr = read_audio_file(clean_file_path)
        noisy_waveform, noisy_sr = read_audio_file(noisy_file_path)
        
        if clean_sr != self.sr or noisy_sr != self.sr:
            raise ValueError(f"Sampling rate mismatch: expected {self.sr}, clean SR = {clean_sr}, noisy SR =  {noisy_sr}")
        
        length = min(clean_waveform.size(1), noisy_waveform.size(1))
        clean_waveform, noisy_waveform = clean_waveform[:, :length], noisy_waveform[:, :length]
        
        norm_factor = torch.sqrt(noisy_waveform.size(1) / torch.sum(noisy_waveform**2))
        clean_waveform, noisy_waveform = clean_waveform * norm_factor, noisy_waveform * norm_factor
        
        if self.reconstruct_signals:
            return clean_waveform.squeeze(0), noisy_waveform.squeeze(0), norm_factor, file_name
        else:
            return clean_waveform.squeeze(0), noisy_waveform.squeeze(0)

def custom_collate_fn(batch: tuple[list[torch.Tensor], list[torch.Tensor]] | \
                             tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[str]],
                             stft_transform: Spectrogram, 
                             feature_transforms, feature_scaler, reconstruct_signal: bool = False) -> \
                                tuple[torch.Tensor, torch.Tensor, torch.Tensor] | \
                                tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[str]]:

    clean_batch, noisy_batch, lengths_batch = [], [], []
    clean_phase_batch, noisy_phase_batch, norm_factors, file_names = [], [], [], []
    
    for item in batch:
        if reconstruct_signal:
            clean_waveform, noisy_waveform, norm_factor, file_name = item
            norm_factors.append(norm_factor)
            file_names.append(file_name)
        else:
            clean_waveform, noisy_waveform = item
        
        clean_complex, noisy_complex = stft_transform(clean_waveform), stft_transform(noisy_waveform)
        
        clean_feature, clean_phase = extract_magnitude_phase(clean_complex)
        noisy_feature, noisy_phase = extract_magnitude_phase(noisy_complex)
        lengths_batch.append(clean_feature.size(-1))
        
        if feature_transforms:
            clean_feature = feature_transforms(clean_feature)
            noisy_feature = feature_transforms(noisy_feature)
        
        if feature_scaler:
            clean_feature = feature_scaler.transform(clean_feature)
            noisy_feature = feature_scaler.transform(noisy_feature)
        
        clean_batch.append(clean_feature.transpose(-1, -2))
        noisy_batch.append(noisy_feature.transpose(-1, -2))

        
        clean_phase_batch.append(clean_phase)
        noisy_phase_batch.append(noisy_phase)
        
    
    clean_batch = torch.nn.utils.rnn.pad_sequence(clean_batch, batch_first=True, padding_value=0.0).transpose(-1, -2).unsqueeze(1)
    noisy_batch = torch.nn.utils.rnn.pad_sequence(noisy_batch, batch_first=True, padding_value=0.0).transpose(-1, -2).unsqueeze(1)
    lengths_batch = torch.tensor(lengths_batch)
    
    if reconstruct_signal:
        return clean_batch, noisy_batch, lengths_batch, clean_phase_batch, noisy_phase_batch, norm_factors, file_names
    else:
        return clean_batch, noisy_batch, lengths_batch
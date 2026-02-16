import torch
from torch import nn
from typing import Callable
from model import UNet
from torchaudio.transforms import Spectrogram, InverseSpectrogram
from torch.amp.autocast_mode import autocast
from torch.amp.grad_scaler import GradScaler
from data_normalizers import MinMaxScaler, ZScoreNormalizer, OnlineZScore
from signal_processing import compute_stft_padding, extract_magnitude_phase, reconstruct_complex_spectrogram
from torchmetrics.functional.audio import scale_invariant_signal_noise_ratio as sisnr_fn

def masked_loss(pred: torch.Tensor, 
                target: torch.Tensor, 
                lengths: torch.Tensor, 
                loss_fn: nn.Module
                ) -> torch.Tensor:
    
    B, C, F, T = pred.shape
    padding_mask = torch.arange(T, device=pred.device).view(1, 1, 1, T) < lengths.view(B, 1, 1, 1)
    padding_mask = padding_mask.expand(B, C, F, T)
    loss = loss_fn(pred, target) * padding_mask
    denom = padding_mask.sum().clamp(min=1)

    return loss.sum() / denom

def masked_waveform_loss(pred: torch.Tensor, 
                         target: torch.Tensor, 
                         lengths: torch.Tensor, 
                         loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]) -> torch.Tensor:
    B, C, T = pred.shape
    padding_mask = torch.arange(T, device=pred.device).view(1, 1, T) < lengths.view(B, 1, 1)
    padding_mask = padding_mask.expand(B, C, T)
    loss = loss_fn(pred * padding_mask, target * padding_mask)
    return - loss.sum() / B
    
def train_one_epoch(model: UNet,
                    dataloader: torch.utils.data.DataLoader,
                    spectrogram_transform: Spectrogram,
                    transform_functions: list,
                    inverse_transforms: list,
                    normalizer: MinMaxScaler | ZScoreNormalizer | OnlineZScore | None,
                    optimizer: torch.optim.Optimizer,
                    loss_fn: nn.Module,
                    scaler: GradScaler,
                    device: str,
                    transform_target: bool = False
                    ) -> float:
    
    model.train()
    total_loss = 0.0

    for batch in dataloader:
        optimizer.zero_grad(set_to_none=True)
        noisy_waveform, clean_waveform, waveform_lengths = batch
        noisy_waveform = noisy_waveform.to(device, non_blocking=True)
        clean_waveform = clean_waveform.to(device, non_blocking=True)
        waveform_lengths = waveform_lengths.to(device, non_blocking=True)
        
        noisy_feature, clean_feature = spectrogram_transform(noisy_waveform), spectrogram_transform(clean_waveform)
    
        stft_lengths = compute_stft_padding(waveform_lengths, hop_length=spectrogram_transform.hop_length)
        stft_lengths = stft_lengths.to(device, non_blocking=True)
        
        for transform in transform_functions:
            noisy_feature = transform(noisy_feature)
            clean_feature = transform(clean_feature) if transform_target else clean_feature
        
        if normalizer is not None:
            noisy_scaled, _ = normalizer.transform(noisy_feature, None, lengths=stft_lengths)
        else:
            noisy_scaled = noisy_feature
            
        with autocast(device_type=device):
            prediction = model(noisy_scaled) * noisy_feature
            
            for inverse_transform in inverse_transforms:
                prediction = inverse_transform(prediction)
                clean_feature = inverse_transform(clean_feature) if transform_target else clean_feature
            
            loss = masked_loss(prediction, clean_feature, stft_lengths, loss_fn)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

    return total_loss / len(dataloader)

def validate(model: UNet, 
             dataloader: torch.utils.data.DataLoader, 
             spectrogram_transform: Spectrogram,
             transform_functions: list, 
             inverse_transforms: list,
             normalizer: MinMaxScaler | ZScoreNormalizer | OnlineZScore | None, 
             device: str, 
             loss_fn: nn.Module | Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
             waveform_loss: bool = False,
             inverse_spectrogram_transform: InverseSpectrogram | None = None,
             transform_target: bool = False
             ) -> float:
    
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for batch in dataloader:
            noisy_waveform, clean_waveform, waveform_lengths = batch
            noisy_waveform = noisy_waveform.to(device, non_blocking=True)
            clean_waveform = clean_waveform.to(device, non_blocking=True)
            waveform_lengths = waveform_lengths.to(device, non_blocking=True)

            noisy_feature, clean_feature = spectrogram_transform(noisy_waveform), spectrogram_transform(clean_waveform)
            
            if waveform_loss:
                noisy_feature, noisy_phase = extract_magnitude_phase(noisy_feature)
            
            stft_lengths = compute_stft_padding(waveform_lengths, hop_length=spectrogram_transform.hop_length)
            stft_lengths = stft_lengths.to(device, non_blocking=True)
            
            for transform in transform_functions:
                noisy_feature = transform(noisy_feature)
                clean_feature = transform(clean_feature) if transform_target else clean_feature
                
            if normalizer is not None:
                noisy_scaled, _ = normalizer.transform(noisy_feature, None, lengths=stft_lengths)
            else:
                noisy_scaled = noisy_feature
                
            with autocast(device_type=device):
                prediction = model(noisy_scaled) * noisy_feature
                
                for inverse_transform in inverse_transforms:
                    prediction = inverse_transform(prediction)
                    clean_feature = inverse_transform(clean_feature) if transform_target else clean_feature
                    
                if waveform_loss and inverse_spectrogram_transform is not None:
                    prediction_complex = reconstruct_complex_spectrogram(prediction, noisy_phase)
                    prediction_waveform = inverse_spectrogram_transform(prediction_complex, length=noisy_waveform.shape[-1])
                    loss = masked_waveform_loss(prediction_waveform, clean_waveform, waveform_lengths, loss_fn)
                else:
    
                    loss = masked_loss(prediction, clean_feature, stft_lengths, loss_fn)

            total_loss += loss.item()

    return total_loss / len(dataloader)
import torch
from torch import nn
from model import UNet
from torch.amp.autocast_mode import autocast
from torch.amp.grad_scaler import GradScaler
from data_normalizers import MinMaxScaler, ZScoreNormalizer, OnlineZScore
from signal_processing import compute_stft_padding

def masked_loss(pred: torch.Tensor, target: torch.Tensor, lengths: torch.Tensor, loss_fn: nn.Module):

    B, C, F, T = pred.shape
    padding_mask = torch.arange(T, device=pred.device).view(1, 1, 1, T) < lengths.view(B, 1, 1, 1)
    padding_mask = padding_mask.expand(B, C, F, T)
    loss = loss_fn(pred * padding_mask, target * padding_mask)
    denom = padding_mask.sum().clamp(min=1)

    return loss / denom

def train_one_epoch(
    model: UNet,
    dataloader: torch.utils.data.DataLoader,
    spectrogram_transforms: list,
    normalizer: MinMaxScaler | ZScoreNormalizer | OnlineZScore | None,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    scaler: GradScaler,
    device: str,
):
    model.train()
    total_loss = 0.0

    for batch in dataloader:
        optimizer.zero_grad(set_to_none=True)
        noisy, clean, waveform_lengths = batch
        noisy = noisy.to(device)
        clean = clean.to(device)
        
        for transform in spectrogram_transforms:
            noisy = transform(noisy)
            clean = transform(clean)
        
        stft_lengths = compute_stft_padding(waveform_lengths, hop_length=spectrogram_transforms[0].hop_length)
        stft_lengths = stft_lengths.to(device)
        
        if normalizer is not None:
            noisy, clean = normalizer.transform(noisy, clean, lengths=stft_lengths)
        
        with autocast(device_type=device):
            predictions = model(noisy) * noisy
            loss = masked_loss(predictions, clean, stft_lengths, loss_fn) # pyright: ignore[reportArgumentType]

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

    return total_loss / len(dataloader)

def validate(model: UNet, dataloader: torch.utils.data.DataLoader, spectrogram_transforms: list, normalizer: MinMaxScaler | ZScoreNormalizer | OnlineZScore | None, device: str, loss_fn: nn.Module):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        with autocast(device_type=device):
            for batch in dataloader:
                noisy, clean, waveform_lengths = batch
                noisy = noisy.to(device)
                clean = clean.to(device)

                for transform in spectrogram_transforms:
                    noisy = transform(noisy)
                    clean = transform(clean)
                    
                stft_lengths = compute_stft_padding(waveform_lengths, hop_length=spectrogram_transforms[0].hop_length)
                stft_lengths = stft_lengths.to(device)
                
                if normalizer is not None:
                    noisy, clean = normalizer.transform(noisy, clean, lengths=stft_lengths)
                    
                prediction = model(noisy) * noisy
                loss = masked_loss(prediction, clean, stft_lengths, loss_fn) # type: ignore

                total_loss += loss.item()

    return total_loss / len(dataloader)
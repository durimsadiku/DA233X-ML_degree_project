import torch
from torchaudio.transforms import MelScale, InverseMelScale

def extract_magnitude_phase(complex_spectrogram: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    magnitude = torch.abs(complex_spectrogram)
    phase = torch.angle(complex_spectrogram)
    return magnitude, phase

def reconstruct_complex_spectrogram(magnitude: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
    return magnitude * torch.exp(1j * phase)


def compute_stft_padding(valid_lengths: torch.Tensor, hop_length: int = 256) -> torch.Tensor:
    return valid_lengths // hop_length + 1

def magnitude_compression(magnitude: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    return magnitude.pow(c)


def inverse_magnitude_compression(compressed_magnitude: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    return compressed_magnitude.pow(1.0 / c)

def logarithmic_compression(magnitude: torch.Tensor, 
                            c: float = 1.0, 
                            epsilon: float = 1.0) -> torch.Tensor:
    return torch.log(epsilon + c * magnitude)

def inverse_logarithmic_compression(compressed_magnitude: torch.Tensor, 
                                    c: float = 1.0, 
                                    epsilon: float = 1.0) -> torch.Tensor:
    return (torch.exp(compressed_magnitude) - epsilon) / c

def log_mel_scale_transform(feature: torch.Tensor,
                            mel_scaler: MelScale | None,
                            n_mels: int = 80,
                            sr: int = 16000,
                            f_min: float = 0,
                            f_max: float | None = 8000,
                            n_stft: int = 257,
                            norm: str | None = "slaney",
                            mel_scale: str = "slaney",
                            epsilon: float = 1e-5
                            ) -> torch.Tensor:
    
    if mel_scaler is None:
        mel_scaler = MelScale(n_mels=n_mels, sample_rate=sr, f_min=f_min, f_max=f_max, n_stft=n_stft, norm=norm, mel_scale=mel_scale)
    
    mel_scaled = mel_scaler(feature)
    return torch.log(mel_scaled + epsilon)
    
                            
def inverse_log_mel_scale_transform(log_mel_spectrogram: torch.Tensor,
                                    inverse_mel_scaler: InverseMelScale | None = None, 
                                    stft_frequency_bins: int = 257,
                                    sample_rate: int = 16000,
                                    n_mels: int = 128,
                                    norm: str | None = "slaney",
                                    mel_scale: str = "slaney",
                                    epsilon: float = 1e-10) -> torch.Tensor:

    
    mel_spectrogram = torch.exp(log_mel_spectrogram) - epsilon
    if inverse_mel_scaler is None:
        inverse_mel_scaler = InverseMelScale(n_stft=stft_frequency_bins, n_mels=n_mels, sample_rate=sample_rate, norm=norm, mel_scale=mel_scale)
    inverse_mel = inverse_mel_scaler(mel_spectrogram)
    return inverse_mel

def log_mel_vocoder_transform(feature: torch.Tensor,
                            mel_scaler: MelScale | None,
                            n_mels: int = 80,
                            sr: int = 16000,
                            f_min: float = 0,
                            f_max: float | None = 8000,
                            n_stft: int = 513,
                            norm: str | None = "slaney",
                            mel_scale: str = "slaney",
                            epsilon: float = 1e-5
                            ) -> torch.Tensor:
    if mel_scaler is None:
        mel_scaler = MelScale(n_mels=n_mels, 
                              sample_rate=sr, 
                              f_min=f_min, 
                              f_max=f_max, 
                              n_stft=n_stft, 
                              norm=norm, 
                              mel_scale=mel_scale)
    mel_scaled = mel_scaler(feature)
    return torch.log(torch.clamp(mel_scaled, min=epsilon))
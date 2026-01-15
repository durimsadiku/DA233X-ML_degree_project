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

def magnitude_compression(magnitude: torch.Tensor, power: float = 1.0, c: float = 1.0) -> torch.Tensor:
    """Compress magnitude spectrum using power-law compression. A good value is c = 0.3 or 0.5.

    Args:
        magnitude (torch.Tensor): magnitude spectrogram
        c (float, optional): compression rate. Defaults to 1.0.

    Raises:
        ValueError: If c is not in the range (0, 1].

    Returns:
        torch.Tensor: compressed magnitude spectrogram
    """
    if power != 1.0:
        magnitude = magnitude.pow(power)
    if c <= 0 or c > 1:
        raise ValueError("Compression factor c must be in the range (0, 1].")
    
    return magnitude.pow(c)


def inverse_magnitude_compression(compressed_magnitude: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    """Inverse of power-law magnitude compression.

    Args:
        compressed_magnitude (torch.Tensor): compressed magnitude spectrogram
        c (float, optional): compression rate used during compression. Defaults to 1.0.
    Returns:
        torch.Tensor: reconstructed magnitude spectrogram
    """
    return compressed_magnitude.pow(1.0 / c)

def logarithmic_compression(magnitude: torch.Tensor, power: float = 2.0, c: float = 1.0, epsilon: float = 1.0) -> torch.Tensor:
    """Compress magnitude spectrum using logarithmic compression.

    Args:
        magnitude (torch.Tensor): magnitude spectrogram
        power (float, optional): power to which magnitude is raised before compression. Defaults to 2.0.
        c (float, optional): scaling factor. Defaults to 1.0.
        epsilon (float, optional): epsilon-value to avoid log(0). 
        Standard formula uses c = 1.0 which results in magnitude(f,t) >= 0. Defaults to 1.

    Returns:
        torch.Tensor: Logarithmically compressed magnitude spectrogram
    """
    if power != 1.0:
        return torch.log(epsilon + c * magnitude.pow(power))
    else:
        return torch.log(epsilon + c * magnitude)

def inverse_logarithmic_compression(compressed_magnitude: torch.Tensor, c: float = 1.0, epsilon: float = 1.0) -> torch.Tensor:
    """Inverse of logarithmic magnitude compression.

    Args:
        compressed_magnitude (torch.Tensor): compressed magnitude spectrogram
        c (float, optional): scaling factor used during compression. Defaults to 1.0.
        epsilon (float, optional): epsilon-value used during compression. Defaults to 1.0.

    Returns:
        torch.Tensor: reconstructed magnitude spectrogram
    """
    return (torch.exp(compressed_magnitude) - epsilon) / c

def log_mel_scale_transform(magnitude: torch.Tensor,
                            mel_scaler: MelScale | None,
                            power: float = 2.0,
                            n_mels: int = 100,
                            sr: int = 16000,
                            f_min: float = 0,
                            f_max: float | None = 8000,
                            n_stft: int = 257,
                            norm: str | None = "slaney",
                            mel_scale: str = "slaney",
                            epsilon: float = 1e-10) -> torch.Tensor:
    magnitude = magnitude.pow(power)
    if mel_scaler is None:
        mel_scaler = MelScale(n_mels=n_mels, sample_rate=sr, f_min=f_min, f_max=f_max, n_stft=n_stft, norm=norm, mel_scale=mel_scale)
        mel_scaled = mel_scaler(magnitude)
    else:
        mel_scaled = mel_scaler(magnitude)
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
    stft_magnitude = inverse_mel_scaler(mel_spectrogram)
    return stft_magnitude
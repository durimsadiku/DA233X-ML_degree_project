from data_normalizers import ZScoreNormalizer, MinMaxScaler
import torch
from torchaudio.transforms import Spectrogram, MelScale
from torch.utils.data import DataLoader
import os
import argparse
from dataset import CustomAudioDataset, custom_collate_fn
from utils import load_config
from signal_processing import magnitude_compression, logarithmic_compression, log_mel_scale_transform, log_mel_vocoder_transform
from functools import partial
import warnings
warnings.filterwarnings("ignore", module="torchaudio") # included because of torchaudio warnings cluttering terminal window

def create_dataloader(dataset, stft_transform, feature_transform) -> DataLoader:
    collate_fn = partial(custom_collate_fn,
                         stft_transform=stft_transform, 
                         feature_transform=feature_transform)
    
    dataloader = DataLoader(dataset=dataset,
                            batch_size=16,
                            shuffle=False,
                            num_workers=4,
                            collate_fn=collate_fn # type: ignore
                            )
    return dataloader

def fit_normalizer(dataloader: DataLoader, normalizer: ZScoreNormalizer | MinMaxScaler, normalizer_save_path: str) -> None:
    normalizer.fit(dataloader=dataloader)
    normalizer.save_state(normalizer_save_path)
    pass

def main():
    parser = argparse.ArgumentParser(
        description="Fit data normalizers to training data"
    )
    
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the configuration file (YAML or JSON)."
    )
    
    parser.add_argument(
        "--run",
        choices=["mag_comp", "log", "mel", "mel_vocoder", "all"],
        required=True,
        nargs="+",
        default=None,
        help="Choose which compression methods to fit normalizers with (passing multiple values is possible): [mag_comp, log, mel, all]"
    )
    
    args = parser.parse_args()
    
    config = load_config(args.config)
    
    target_clean_dir = config.get("target_clean_dir", "data/clean")
    target_noisy_dir = config.get("target_noisy_dir", "data/noisy")
    
    sr = config["audio"]["target_sr"]
    
    data_normalizer_dir = config.get("data_normalizer_dir", "fitted_normalizers")
    
    stft_params = config.get("stft_parameters", {})
    mag_comp_params = config.get("mag_comp_parameters", {})
    log_comp_params = config.get("log_comp_parameters", {})
    mel_scale_params = config.get("mel_scale_parameters", {})
    mel_vocoder_params = config.get("mel_vocoder_parameters", {})
    
    for norm_dir in ["mag_comp", "log", "mel", "mel_vocoder"]:
        os.makedirs(os.path.join(data_normalizer_dir, norm_dir), exist_ok=True)
    
    min_max_range = config.get("min_max_range", {})
    
    target_clean_train_dir = os.path.join(target_clean_dir, "train")
    target_noisy_train_dir = os.path.join(target_noisy_dir, "train")
    
    train_dataset = CustomAudioDataset(clean_path=target_clean_train_dir,
                                       noisy_path=target_noisy_train_dir,
                                       sr=sr,
                                       segment_waveforms=False)
    
    arg_run = args.run
    
    if "mag_comp" in arg_run or "all" in arg_run:
        print("Fitting normalizers with magnitude compressed spectrograms...\n")
        mag_comp_fitted_z_score_path = os.path.join(data_normalizer_dir, "mag_comp", f"z_score_c_{mag_comp_params["c"]}.pt")
        mag_comp_fitted_min_max_path = os.path.join(data_normalizer_dir, "mag_comp", f"min_max_scaler_min_{min_max_range["min"]}_max_{min_max_range["max"]}_c_{mag_comp_params["c"]}.pt")
        
        mag_stft_transform = Spectrogram(n_fft=stft_params["n_fft"],
                                    win_length=stft_params["window_length"],
                                    hop_length=stft_params["hop_length"],
                                    power=mag_comp_params["power"])
        
        mag_com_func = partial(magnitude_compression, c=mag_comp_params["c"])
        mag_dataloader = create_dataloader(train_dataset, mag_stft_transform, mag_com_func)
        
        z_score_normalizer = ZScoreNormalizer(n_features=stft_params["n_fft"] // 2 + 1)
        min_max_scaler = MinMaxScaler(min_max_range["min"], min_max_range["max"])
        
        print("Fitting Z-Score normalizer...")
        fit_normalizer(mag_dataloader, z_score_normalizer, mag_comp_fitted_z_score_path)
        print("Done!")
        print("Fitting min-max scaler...")
        fit_normalizer(mag_dataloader, min_max_scaler, mag_comp_fitted_min_max_path)
        print("Done!")
        

    if "log" in arg_run or "all" in arg_run:
        print("Fitting normalizers with logarithmically compressed spectrograms...\n")
        log_comp_fitted_z_score_path = os.path.join(data_normalizer_dir, "log", f"z_score_c_{log_comp_params["c"]}_eps_{log_comp_params["epsilon"]}.pt")
        log_comp_fitted_min_max_path = os.path.join(data_normalizer_dir, "log", f"min_max_scaler_min_{min_max_range["min"]}_max_{min_max_range["max"]}_c_{log_comp_params["c"]}_eps_{log_comp_params["epsilon"]}.pt")
        
        log_stft_transform = Spectrogram(n_fft=stft_params["n_fft"],
                                    win_length=stft_params["window_length"],
                                    hop_length=stft_params["hop_length"],
                                    power=log_comp_params["power"])
        
        log_comp_func = partial(logarithmic_compression, c=log_comp_params["c"], epsilon=log_comp_params["epsilon"])
        log_dataloader = create_dataloader(train_dataset, log_stft_transform, log_comp_func)
        
        z_score_normalizer = ZScoreNormalizer(n_features=stft_params["n_fft"] // 2 + 1)
        min_max_scaler = MinMaxScaler(min_max_range["min"], min_max_range["max"])
        
        print("Fitting Z-Score normalizer...")
        fit_normalizer(log_dataloader, z_score_normalizer, log_comp_fitted_z_score_path)
        print("Done!")
        print("Fitting min-max scaler...")
        fit_normalizer(log_dataloader, min_max_scaler, log_comp_fitted_min_max_path)
        print("Done!\n")
    
    if "mel" in arg_run or "all" in arg_run:
        print("Fitting normalizers with mel-scaled spectrograms...\n")
        mel_scale_fitted_z_score_path = os.path.join(data_normalizer_dir, "mel", f"z_score_nmels_{mel_scale_params["n_mels"]}_mel_scale_{mel_scale_params["mel_scale"]}.pt")
        mel_scale_fitted_min_max_path = os.path.join(data_normalizer_dir, "mel", f"min_max_scaler_min_{min_max_range["min"]}_max_{min_max_range["max"]}_nmels_{mel_scale_params["n_mels"]}_mel_scale_{mel_scale_params["mel_scale"]}.pt")
        mel_scaler = MelScale(n_mels=mel_scale_params["n_mels"],
                              sample_rate=sr,
                              f_min=mel_scale_params["f_min"],
                              f_max=mel_scale_params["f_max"],
                              n_stft=mel_scale_params["n_stft"],
                              norm=mel_scale_params["norm"],
                              mel_scale=mel_scale_params["mel_scale"])
        
        mel_stft_transform = Spectrogram(n_fft=stft_params["n_fft"],
                                        win_length=stft_params["window_length"],
                                        hop_length=stft_params["hop_length"],
                                        power=mel_scale_params["power"])
        log_mel_func = partial(log_mel_scale_transform, mel_scaler=mel_scaler, epsilon=mel_scale_params["epsilon"])
        mel_dataloader = create_dataloader(train_dataset, mel_stft_transform, log_mel_func)
        z_score_normalizer = ZScoreNormalizer(n_features=mel_scale_params["n_mels"])
        min_max_scaler = MinMaxScaler(min_max_range["min"], min_max_range["max"])
        
        print("Fitting Z-Score normalizer...")
        fit_normalizer(mel_dataloader, z_score_normalizer, mel_scale_fitted_z_score_path)
        print("Done!")
        print("Fitting min-max scaler...")
        
        fit_normalizer(mel_dataloader, min_max_scaler, mel_scale_fitted_min_max_path)
        print("Done!\n")
        
    if "mel_vocoder" in arg_run or "all" in arg_run:
        print("Fitting normalizers with mel-scaled spectrograms for vocoder...\n")
        mel_vocoder_fitted_z_score_path = os.path.join(data_normalizer_dir, "mel_vocoder", f"z_score_nmels_{mel_vocoder_params["n_mels"]}_mel_scale_{mel_vocoder_params["mel_scale"]}.pt")
        mel_vocoder_fitted_min_max_path = os.path.join(data_normalizer_dir, "mel_vocoder", f"min_max_scaler_min_{min_max_range["min"]}_max_{min_max_range["max"]}_nmels_{mel_vocoder_params["n_mels"]}_mel_scale_{mel_vocoder_params["mel_scale"]}.pt")
        
        mel_vocoder_scaler = MelScale(n_mels=mel_vocoder_params["n_mels"],
                                sample_rate=sr,
                                f_min=mel_vocoder_params["f_min"],
                                f_max=mel_vocoder_params["f_max"],
                                n_stft=mel_vocoder_params["n_stft"],
                                norm=mel_vocoder_params["norm"],
                                mel_scale=mel_vocoder_params["mel_scale"])
        
        mel_vocoder_stft_transform = Spectrogram(n_fft=mel_vocoder_params["n_fft"],
                                        win_length=mel_vocoder_params["window_length"],
                                        hop_length=mel_vocoder_params["hop_length"],
                                        power=mel_vocoder_params["power"])
        
        
        log_mel_vocoder_func = partial(log_mel_vocoder_transform, mel_scaler=mel_vocoder_scaler, epsilon=mel_vocoder_params["epsilon"])
        mel_vocoder_dataloader = create_dataloader(train_dataset, mel_vocoder_stft_transform, log_mel_vocoder_func)
        z_score_normalizer = ZScoreNormalizer(n_features=mel_vocoder_params["n_mels"])
        min_max_scaler = MinMaxScaler(min_max_range["min"], min_max_range["max"])
        
        print("Fitting Z-Score normalizer...")
        fit_normalizer(mel_vocoder_dataloader, z_score_normalizer, mel_vocoder_fitted_z_score_path)
        print("Done!")
        print("Fitting min-max scaler...")
        fit_normalizer(mel_vocoder_dataloader, min_max_scaler, mel_vocoder_fitted_min_max_path)
        print("Done!\n")
        pass
    
if __name__ == "__main__":
    main()
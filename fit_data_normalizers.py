from data_normalizers import ZScoreNormalizer, MinMaxScaler
from torchaudio.transforms import Spectrogram, MelScale
from torch.utils.data import DataLoader
import os
import argparse
from dataset import CustomAudioDataset, custom_collate_fn
from utils import load_config
from signal_processing import magnitude_compression, logarithmic_compression, log_mel_scale_transform
from functools import partial
import warnings

def create_dataloader(dataset, stft_transform, feature_transform) -> DataLoader:
    collate_fn = partial(custom_collate_fn,
                         stft_transform=stft_transform, 
                         feature_transforms=feature_transform,
                         feature_scaler=None,
                         reconstruct_signal=False)
    dataloader = DataLoader(dataset=dataset,
                            batch_size=8,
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
    warnings.filterwarnings("ignore") # included because of torchaudio warnings cluttering terminal window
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
        choices=["power-law", "log", "mel", "all"],
        required=True,
        nargs="+",
        default=None,
        help="Choose which compression methods to fit normalizers with (passing multiple values is possible): [power-law, log, mel, all]"
    )
    
    args = parser.parse_args()
    
    config = load_config(args.config)
    
    target_clean_dir = config.get("target_clean_dir", "data/clean")
    target_noisy_dir = config.get("target_noisy_dir", "data/noisy")
    
    sr = config["audio"]["target_sr"]
    
    data_normalizer_dir = config.get("data_normalizer_dir", "fitted_normalizers")
    
    stft_params = config.get("stft_parameters", {})
    power_law_params = config.get("mag_comp_parameters", {})
    log_comp_params = config.get("log_comp_parameters", {})
    mel_scale_params = config.get("mel_scale_parameters", {})
    
    for norm_dir in ["power_law", "log", "mel"]:
        os.makedirs(os.path.join(data_normalizer_dir, norm_dir), exist_ok=True)
    
    min_max_range = config.get("min_max_range", {})
    
    target_clean_train_dir = os.path.join(target_clean_dir, "train")
    target_noisy_train_dir = os.path.join(target_noisy_dir, "train")
    
    train_dataset = CustomAudioDataset(clean_path=target_clean_train_dir,
                                       noisy_path=target_noisy_train_dir,
                                       sr=sr,
                                       reconstruct_signals=False)
    
    stft_transform = Spectrogram(n_fft=stft_params["n_fft"],
                                 win_length=stft_params["window_length"],
                                 hop_length=stft_params["hop_length"],
                                 power=stft_params["power"])
    
    arg_run = args.run
    
    if "power-law" in arg_run or "all" in arg_run:
        print("Fitting normalizers with power-law compressed spectrograms...\n")
        power_law_fitted_z_score_path = os.path.join(data_normalizer_dir, "power_law", f"z_score_c_{power_law_params["c"]}.pt")
        power_law_fitted_min_max_path = os.path.join(data_normalizer_dir, "power_law", f"min_max_scaler_min_{min_max_range["min"]}_max_{min_max_range["max"]}_c_{power_law_params["c"]}.pt")
        
        mag_com_func = partial(magnitude_compression, power=power_law_params["power"], c=power_law_params["c"])
        dataloader = create_dataloader(train_dataset, stft_transform, mag_com_func)
        
        z_score_normalizer = ZScoreNormalizer(n_features=stft_params["n_fft"] // 2 + 1)
        min_max_scaler = MinMaxScaler(min_max_range["min"], min_max_range["max"])
        
        print("Fitting Z-Score normalizer...")
        fit_normalizer(dataloader, z_score_normalizer, power_law_fitted_z_score_path)
        print("Done!")
        print("Fitting min-max scaler...")
        fit_normalizer(dataloader, min_max_scaler, power_law_fitted_min_max_path)
        print("Done!")
        

    if "log" in arg_run or "all" in arg_run:
        print("Fitting normalizers with logarithmically compressed spectrograms...\n")
        log_comp_fitted_z_score_path = os.path.join(data_normalizer_dir, "log", f"z_score_c_{log_comp_params["c"]}_eps_{log_comp_params["epsilon"]}.pt")
        log_comp_fitted_min_max_path = os.path.join(data_normalizer_dir, "log", f"min_max_scaler_min_{min_max_range["min"]}_max_{min_max_range["max"]}_c_{log_comp_params["c"]}_eps_{log_comp_params["epsilon"]}.pt")
        
        log_comp_func = partial(logarithmic_compression, power=log_comp_params["power"], c=log_comp_params["c"], epsilon=log_comp_params["epsilon"])
        dataloader = create_dataloader(train_dataset, stft_transform, log_comp_func)
        
        z_score_normalizer = ZScoreNormalizer(n_features=stft_params["n_fft"] // 2 + 1)
        min_max_scaler = MinMaxScaler(min_max_range["min"], min_max_range["max"])
        print("Fitting Z-Score normalizer...")
        fit_normalizer(dataloader, z_score_normalizer, log_comp_fitted_z_score_path)
        print("Done!")
        print("Fitting min-max scaler...")
        fit_normalizer(dataloader, min_max_scaler, log_comp_fitted_min_max_path)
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
        log_mel_func = partial(log_mel_scale_transform, mel_scaler=mel_scaler, power=mel_scale_params["power"], epsilon=mel_scale_params["epsilon"])
        
        z_score_normalizer = ZScoreNormalizer(n_features=mel_scale_params["n_mels"])
        min_max_scaler = MinMaxScaler(min_max_range["min"], min_max_range["max"])
        
        dataloader = create_dataloader(train_dataset, stft_transform, log_mel_func)
        print("Fitting Z-Score normalizer...")
        fit_normalizer(dataloader, z_score_normalizer, mel_scale_fitted_z_score_path)
        print("Done!")
        print("Fitting min-max scaler...")
        
        fit_normalizer(dataloader, min_max_scaler, mel_scale_fitted_min_max_path)
        print("Done!\n")
        pass
    
if __name__ == "__main__":
    main()
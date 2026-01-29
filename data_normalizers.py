import torch
from torch.utils.data import DataLoader

class MinMaxScaler:
    def __init__(self, new_min: float = 0.0, new_max: float = 1.0, device="cpu") -> None:
        
        self.min_val = new_min
        self.max_val = new_max
        self.device = device
            
        self.noisy_min = torch.tensor(torch.inf).to(device)
        self.noisy_max = torch.tensor(-torch.inf).to(device)
        
        self.clean_min = torch.tensor(torch.inf).to(device)
        self.clean_max = torch.tensor(-torch.inf).to(device)
        
        self._is_fitted = False
        
    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise ValueError("Cannot transform data before data is fitted.")
        
    def _reset_statistics(self) -> None:
        self.noisy_min = torch.tensor(torch.inf)
        self.noisy_max = torch.tensor(-torch.inf)
        self.clean_min = torch.tensor(torch.inf)
        self.clean_max = torch.tensor(-torch.inf)
    
    def _flatten_and_mask(self, data: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # Ensures that the padded zeros are not included in the computation
        B, _, F, T = data.shape
        data = data.squeeze(1)
        
        mask = torch.arange(T)[None, :] < lengths[:, None]
        flattened = data.permute(0, 2, 1)[mask]
        return flattened
    
    def to(self, new_device: str) -> None:
        self.noisy_min = self.noisy_min.to(new_device)
        self.noisy_max = self.noisy_max.to(new_device)
        self.clean_min = self.clean_min.to(new_device)
        self.clean_max = self.clean_max.to(new_device)
        
    def fit(self, dataloader: DataLoader, reset_statistics: bool = True) -> None:
        if reset_statistics:
            self._reset_statistics()
    
        for batch in dataloader:
            # batch might contain more elements but we only need clean and noisy features, as well as the true length of each sample
            
            noisy_batch, clean_batch, lengths_batch = batch[0], batch[1], batch[2]  
            
            noisy_flat = self._flatten_and_mask(noisy_batch, lengths_batch)
            clean_flat = self._flatten_and_mask(clean_batch, lengths_batch)
            
            self.noisy_min = torch.min(noisy_flat.min(), self.noisy_min)
            self.clean_min = torch.min(clean_flat.min(), self.clean_min)
            
            self.noisy_max = torch.max(noisy_flat.max(), self.noisy_max)
            self.clean_max = torch.max(clean_flat.max(), self.clean_max)

        self._is_fitted = True
    def _transform_function(self, data: torch.Tensor, data_min, data_max) -> torch.Tensor:
        return self.min_val + (data - data_min) * (self.max_val - self.min_val) / (data_max - data_min)
        
    
    def _inverse_transform_function(self, scaled_data: torch.Tensor, data_min, data_max) -> torch.Tensor:
        return data_min + (scaled_data - self.min_val) * (data_max - data_min) / (self.max_val - self.min_val)
    
    def transform(self, noisy_data: torch.Tensor | None, clean_data: torch.Tensor | None, lengths: torch.Tensor | None = None) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        self._check_fitted()
        noisy_transformed = self._transform_function(noisy_data, self.noisy_min, self.noisy_max) if noisy_data is not None else None
        clean_transformed = self._transform_function(clean_data, self.clean_min, self.clean_max) if clean_data is not None else None
        return (noisy_transformed, clean_transformed)
    
    def inverse_transform(self, noisy_scaled: torch.Tensor | None, clean_scaled: torch.Tensor | None) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        self._check_fitted()
        
        noisy_data = self._inverse_transform_function(noisy_scaled, self.noisy_min, self.noisy_max) if noisy_scaled is not None else None
        clean_data = self._inverse_transform_function(clean_scaled, self.clean_min, self.clean_max) if clean_scaled is not None else None
        return (noisy_data, clean_data)
    
    def save_state(self, file_path: str) -> None:
        self._check_fitted()
        state = {
            "min_val": self.min_val,
            "max_val": self.max_val,
            "noisy_min" : self.noisy_min,
            "noisy_max" : self.noisy_max,
            "clean_min": self.clean_min,
            "clean_max": self.clean_max,
        }
        torch.save(state, file_path)
    
    def load_state(self, file_path: str, device: str = "cpu") -> None:
        state = torch.load(file_path, map_location=device)
        self.min_val = state["min_val"]
        self.max_val = state["max_val"]
        
        self.noisy_min = state["noisy_min"]
        self.noisy_max = state["noisy_max"]
        
        self.clean_min = state["clean_min"]
        self.clean_max = state["clean_max"]        
        self._is_fitted = True
        self.to(device)

class ZScoreNormalizer:
    def __init__(self, n_features: int = 257, device: str = "cpu"):
        
        self.n_features = n_features
        
        self.device = device

        self.noisy_mean = torch.zeros(n_features, dtype=torch.float64)
        self.noisy_std = torch.zeros(n_features, dtype=torch.float64)
                
        self.clean_mean = torch.zeros(n_features, dtype=torch.float64)
        self.clean_std = torch.zeros(n_features, dtype=torch.float64)
        
        self._is_fitted = False
        
    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise ValueError("Cannot transform data before data is fitted.")
    
    def _flatten_and_mask(self, data: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # Ensures that padded values are not included in the computation
        B, _, F, T = data.shape
        data = data.squeeze(1)
        
        mask = torch.arange(T)[None, :] < lengths[:, None]
        flattened = data.permute(0, 2, 1)[mask]
        return flattened
    
    def to(self, device: str) -> None:
        self.clean_mean = self.clean_mean.to(device)
        self.clean_std = self.clean_std.to(device)
        self.noisy_mean = self.noisy_mean.to(device)
        self.noisy_std = self.noisy_std.to(device)
        
    def fit(self, dataloader: DataLoader) -> None:
        
        feature_count = 0
        
        noisy_sum = torch.zeros(self.n_features)
        noisy_squared_sum = torch.zeros(self.n_features)
        
        clean_sum = torch.zeros(self.n_features)
        clean_squared_sum = torch.zeros(self.n_features)
        
        for batch in dataloader:
            # batch might contain more elements but we only need clean and noisy features, as well as the true length of each sample
            noisy_batch, clean_batch, lengths_batch = batch[0], batch[1], batch[2]
            
            if clean_batch.shape[-2] != self.n_features or noisy_batch.shape[-2] != self.n_features:
                raise ValueError(f"Dimension mismatch between batches and n_features - \
                    clean_batch shape: {clean_batch.shape} - noisy_batch shape: {noisy_batch.shape} - n_features: {self.n_features}")
            
            noisy_flat = self._flatten_and_mask(noisy_batch, lengths_batch)
            clean_flat = self._flatten_and_mask(clean_batch, lengths_batch)

            noisy_sum += noisy_flat.sum(0)
            noisy_squared_sum += noisy_flat.square().sum(0)
            
            clean_sum += clean_flat.sum(0)
            clean_squared_sum += clean_flat.square().sum(0)
                        
            feature_count += clean_flat.shape[0]

        self.noisy_mean = noisy_sum / feature_count
        self.noisy_std = torch.sqrt(noisy_squared_sum / feature_count - self.noisy_mean.square())

        self.clean_mean = clean_sum / feature_count
        self.clean_std = torch.sqrt(clean_squared_sum / feature_count - self.clean_mean.square())
        
        self.noisy_mean = self.noisy_mean.view(1, 1, -1, 1).to(torch.float32)
        self.noisy_std = self.noisy_std.view(1, 1, -1, 1).to(torch.float32)
        self.clean_mean = self.clean_mean.view(1, 1, -1, 1).to(torch.float32)
        self.clean_std = self.clean_std.view(1, 1, -1, 1).to(torch.float32)
        self._is_fitted = True
        
    def _transform_function(self, data: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        return (data - mean) / std
    
    def _inverse_transform_function(self, scaled_data: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        return scaled_data * std + mean
    
    def transform(self, noisy_data: torch.Tensor | None, clean_data: torch.Tensor | None, lengths: torch.Tensor | None = None) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        self._check_fitted()
        noisy_transformed =  self._transform_function(noisy_data, self.noisy_mean, self.noisy_std) if noisy_data is not None else None
        clean_transformed = self._transform_function(clean_data, self.clean_mean, self.clean_std) if clean_data is not None else None
        return (noisy_transformed, clean_transformed)
        
    def inverse_transform(self, noisy_transformed: torch.Tensor | None, clean_transformed: torch.Tensor | None) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        self._check_fitted()
        noisy_data = self._inverse_transform_function(noisy_transformed, self.noisy_mean, self.noisy_std) if noisy_transformed is not None else None
        clean_data = self._inverse_transform_function(clean_transformed, self.clean_mean, self.clean_std) if clean_transformed is not None else None
        return (noisy_data, clean_data)
    
    def save_state(self, file_path: str) -> None:
        self._check_fitted()
        state = {
            "n_features": self.n_features,
            "noisy_mean": self.noisy_mean,
            "noisy_std": self.noisy_std,
            "clean_mean": self.clean_mean,
            "clean_std": self.clean_std,
        }
        torch.save(state, file_path)
    
    def load_state(self, file_path: str, device: str = "cpu") -> None:
        state = torch.load(file_path, device)
        
        self.n_features = state["n_features"]
        
        self.noisy_mean = state["noisy_mean"]
        self.noisy_std = state["noisy_std"]
        self.clean_mean = state["clean_mean"]
        self.clean_std = state["clean_std"]
        self._is_fitted = True
        self.to(device)

class OnlineZScore:
    def __init__(self, n_features: int = 257) -> None:
        self.n_features = n_features

    def _transform_function(self, data: torch.Tensor, mask: torch.Tensor):
        N = mask.sum(dim=-1, keepdim=True).clamp(min=1)
        
        data_mean = data.sum(dim=-1, keepdim=True) / N
        
        data_std = torch.sqrt(((data - data_mean) ** 2 * mask).sum(dim=-1, keepdim=True) / N)
        
        data_transformed = (data - data_mean) / data_std * mask
        return data_transformed
    
    def transform(self,noisy_data: torch.Tensor, clean_data: torch.Tensor | None,  lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        noisy_transformed = None
        clean_transformed = None
        
        B, C, F, T = noisy_data.shape
        
        mask = torch.arange(T).reshape(1, 1, 1, T) < lengths.reshape(B, 1, 1, 1)
        mask = mask.expand(B, C, F, T)
        
        noisy_transformed = self._transform_function(noisy_data, mask)
        
        if clean_data is not None:
            clean_transformed = self._transform_function(clean_data, mask)

        return (noisy_transformed, clean_transformed)
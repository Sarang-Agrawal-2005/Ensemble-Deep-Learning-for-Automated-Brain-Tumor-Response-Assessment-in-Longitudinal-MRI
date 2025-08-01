import json
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import logging
from typing import Dict, List, Tuple
import random
from multiprocessing import Pool, cpu_count
import pickle
from tqdm import tqdm

class LUMIEREDatasetRevised(Dataset):
    def __init__(self, patients_json_path: str, base_path: str, split: str = "train", 
                 augment: bool = True, cache_data: bool = True, use_all_data: bool = False):
        
        self.base_path = Path(base_path)
        self.split = split
        self.augment = augment and split == "train"
        self.cache_data = cache_data
        self.cache_dir = Path("cache")
        self.cache_dir.mkdir(exist_ok=True)
        
        # Load patient data
        logging.info("Loading patients.json...")
        with open(patients_json_path, 'r') as f:
            patients_data = json.load(f)
        
        # Extract all cases
        logging.info("Extracting cases from patient data...")
        self.cases = []
        for patient_id, patient_data in tqdm(patients_data.items(), desc="Processing patients"):
            for case_id, case_data in patient_data.items():
                if case_id.startswith('case_'):
                    self.cases.append({
                        'patient_id': patient_id,
                        'case_id': case_id,
                        'baseline_path': case_data['baseline_registered'],
                        'followup_path': case_data['followup_registered'],
                        'response': int(case_data['response'])
                    })
        
        # Split data reproducibly (unless using all data)
        if not use_all_data:
            random.seed(42)
            random.shuffle(self.cases)
            split_idx = int(0.8 * len(self.cases))
            
            if split == "train":
                self.cases = self.cases[:split_idx]
            else:
                self.cases = self.cases[split_idx:]
        
        logging.info(f"{split} dataset: {len(self.cases)} cases")
        
        # Class distribution analysis
        class_counts = {}
        for case in self.cases:
            resp = case['response']
            class_counts[resp] = class_counts.get(resp, 0) + 1
        
        logging.info(f"Class distribution: {class_counts}")
        
        # Cache management
        self.cached_volumes = {}
        if self.cache_data:
            self._setup_caching()
    
    def _setup_caching(self):
        """Setup efficient caching system with progress bars"""
        cache_file = self.cache_dir / f"cached_volumes_{self.split}.pkl"
        
        if cache_file.exists():
            logging.info(f"Loading cached data from {cache_file}")
            try:
                with open(cache_file, 'rb') as f:
                    self.cached_volumes = pickle.load(f)
                logging.info(f"Loaded {len(self.cached_volumes)} cached volumes")
                return
            except Exception as e:
                logging.warning(f"Failed to load cache: {e}")
        
        # Cache data with multiprocessing and progress tracking
        logging.info("Caching dataset in memory with multiprocessing...")
        
        # Prepare arguments for multiprocessing
        args_list = [(i, case) for i, case in enumerate(self.cases)]
        
        # Use multiprocessing to load data faster
        num_processes = min(16, cpu_count())
        
        with Pool(processes=num_processes) as pool:
            results = []
            with tqdm(total=len(args_list), desc=f"Caching {self.split} cases") as pbar:
                for result in pool.imap_unordered(self._load_case_for_cache, args_list):
                    results.append(result)
                    pbar.update(1)
        
        # Store results
        for idx, volume in results:
            if volume is not None:
                self.cached_volumes[idx] = volume
        
        # Save cache
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(self.cached_volumes, f)
            logging.info(f"Saved cache to {cache_file}")
        except Exception as e:
            logging.warning(f"Failed to save cache: {e}")
        
        logging.info(f"Dataset caching complete: {len(self.cached_volumes)} volumes cached")
    
    def _load_case_for_cache(self, args):
        """Load case for caching (used in multiprocessing)"""
        idx, case = args
        try:
            volume = self._load_case_volume(case)
            return idx, volume
        except Exception as e:
            logging.error(f"Failed to load case {idx}: {e}")
            return idx, None
    
    def _load_case_volume(self, case: Dict) -> np.ndarray:
        """Load 8-channel volume (4 baseline + 4 followup)"""
        volumes = []
        
        # Load baseline modalities
        baseline_path = self.base_path / case['baseline_path']
        for i in range(4):  # T1, T1c, T2, FLAIR
            modality_file = baseline_path / f"{baseline_path.name}_{i:04d}.nii.gz"
            if modality_file.exists():
                img = nib.load(str(modality_file))
                volume = np.asarray(img.dataobj, dtype=np.float32)
                volume = self._normalize_volume(volume)
                volumes.append(volume)
            else:
                logging.warning(f"Missing baseline modality {i} for {case['case_id']}")
                volumes.append(np.zeros((128, 128, 128), dtype=np.float32))
        
        # Load followup modalities
        followup_path = self.base_path / case['followup_path']
        for i in range(4):  # T1, T1c, T2, FLAIR
            modality_file = followup_path / f"{followup_path.name}_{i:04d}.nii.gz"
            if modality_file.exists():
                img = nib.load(str(modality_file))
                volume = np.asarray(img.dataobj, dtype=np.float32)
                volume = self._normalize_volume(volume)
                volumes.append(volume)
            else:
                logging.warning(f"Missing followup modality {i} for {case['case_id']}")
                volumes.append(np.zeros((128, 128, 128), dtype=np.float32))
        
        # Stack to 8-channel volume
        multi_channel_volume = np.stack(volumes, axis=0)  # Shape: (8, H, W, D)
        return multi_channel_volume
    
    def _normalize_volume(self, volume: np.ndarray) -> np.ndarray:
        """Robust volume normalization"""
        # Clip extreme outliers
        p1, p99 = np.percentile(volume, [1, 99])
        volume = np.clip(volume, p1, p99)
        
        # Z-score normalization
        mean, std = np.mean(volume), np.std(volume)
        if std > 0:
            volume = (volume - mean) / std
        
        # Resize to standard dimensions if needed
        target_size = (128, 128, 128)
        if volume.shape != target_size:
            volume = self._resize_volume(volume, target_size)
        
        return volume
    
    def _resize_volume(self, volume: np.ndarray, target_size: Tuple[int, int, int]) -> np.ndarray:
        """Efficient volume resizing"""
        from scipy.ndimage import zoom
        
        current_size = volume.shape
        zoom_factors = [t/c for t, c in zip(target_size, current_size)]
        
        resized_volume = zoom(volume, zoom_factors, order=1, prefilter=False)
        return resized_volume
    
    def _augment_volume(self, volume: np.ndarray) -> np.ndarray:
        """Enhanced data augmentation"""
        if not self.augment:
            return volume
        
        # Random flipping
        if random.random() < 0.5:
            axis = random.choice([1, 2, 3])
            volume = np.flip(volume, axis=axis).copy()
        
        # Random rotation with valid axes
        if random.random() < 0.3:
            from scipy.ndimage import rotate
            angle = random.uniform(-12, 12)
            axis_pair = random.choice([(0, 1), (0, 2), (1, 2)])  # Valid 3D rotation axes
            
            for c in range(volume.shape[0]):
                volume[c] = rotate(
                    volume[c], angle, axes=axis_pair, 
                    reshape=False, order=1, prefilter=False
                )
        
        # Modality-specific intensity augmentation
        for c in range(volume.shape[0]):
            modality_type = c % 4  # 0: T1, 1: T1c, 2: T2, 3: FLAIR
            
            if modality_type in [0, 1] and random.random() < 0.3:  # T1, T1c
                gamma = random.uniform(0.85, 1.15)
                volume[c] = np.sign(volume[c]) * (np.abs(volume[c]) ** gamma)
            
            elif modality_type == 2 and random.random() < 0.3:  # T2
                alpha = random.uniform(0.88, 1.12)
                volume[c] = np.clip(volume[c] * alpha, -3, 3)
            
            elif modality_type == 3 and random.random() < 0.2:  # FLAIR
                noise = np.random.normal(0, 0.02, volume[c].shape).astype(np.float32)
                volume[c] = volume[c] + noise
        
        return volume
    
    def __len__(self):
        return len(self.cases)
    
    def __getitem__(self, idx):
        # Load volume (from cache if available)
        if self.cache_data and idx in self.cached_volumes:
            volume = self.cached_volumes[idx].copy()
        else:
            case = self.cases[idx]
            volume = self._load_case_volume(case)
        
        # Apply augmentation
        volume = self._augment_volume(volume)
        
        # Get label and metadata
        case = self.cases[idx]
        label = case['response']
        
        return {
            'volume': torch.from_numpy(volume).float(),
            'label': torch.tensor(label, dtype=torch.long),
            'patient_id': case['patient_id'],
            'case_id': case['case_id']
        }

def create_optimized_data_loaders(patients_json_path: str, base_path: str, config: Dict) -> Tuple[DataLoader, DataLoader]:
    """Create optimized data loaders"""
    
    # Create datasets
    train_dataset = LUMIEREDatasetRevised(
        patients_json_path=patients_json_path,
        base_path=base_path,
        split="train",
        augment=True,
        cache_data=config['hardware']['cache_dataset']
    )
    
    val_dataset = LUMIEREDatasetRevised(
        patients_json_path=patients_json_path,
        base_path=base_path,
        split="val",
        augment=False,
        cache_data=config['hardware']['cache_dataset']
    )
    
    # Create weighted sampler for class imbalance
    train_labels = [case['response'] for case in train_dataset.cases]
    class_weights = config['class_handling']['weights']
    sample_weights = [class_weights[label] for label in train_labels]
    
    train_sampler = torch.utils.data.WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    
    # Create optimized data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['hardware']['batch_size'],
        sampler=train_sampler,
        num_workers=config['hardware']['num_workers'],
        pin_memory=config['hardware']['pin_memory'],
        persistent_workers=config['hardware']['persistent_workers'],
        prefetch_factor=config['hardware']['prefetch_factor']
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['hardware']['batch_size'],
        shuffle=False,
        num_workers=config['hardware']['num_workers'],
        pin_memory=config['hardware']['pin_memory'],
        persistent_workers=config['hardware']['persistent_workers'],
        prefetch_factor=2
    )
    
    return train_loader, val_loader

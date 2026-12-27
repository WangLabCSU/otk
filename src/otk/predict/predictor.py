#!/usr/bin/env python
"""
Predictor for ecDNA Models

Unified prediction interface for all model types:
- XGBoost models (xgb_new, xgb_paper)
- Neural network models (transformer, baseline_mlp, etc.)
- TabPFN model (with auto-download support for large file)
"""

import pandas as pd
import numpy as np
import os
import yaml
import pickle
import logging
from tqdm import tqdm
from pathlib import Path

# torch is imported lazily. On macOS both torch and xgboost bundle their own
# OpenMP (libomp) runtime; loading two OpenMP runtimes into one process and
# running heavy compute in both corrupts memory and segfaults. XGBoost and
# TabPFN prediction must therefore never import torch, so it is resolved on
# demand inside the neural-network code paths only.


def _torch():
    """Import and return the torch module on first neural-network use."""
    import torch

    return torch


def _is_torch_archive(path: Path) -> bool:
    """Return True when a ``.pkl`` is a ``torch.save`` zip archive.

    ``torch.save`` writes a zip container (starting with ``b'PK'``), whereas a
    plain pickle such as an XGBoost or TabPFN model starts with the pickle
    protocol opcode ``b'\\x80'``. Sniffing the magic bytes lets XGBoost/TabPFN
    models load without importing torch at all.
    """
    with open(path, "rb") as handle:
        return handle.read(2) == b"PK"

logger = logging.getLogger(__name__)

RANDOM_SEED = 2026


def validate_prediction_threshold(threshold):
    """Return a finite probability threshold in the closed unit interval."""
    try:
        value = float(threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError("Prediction threshold must be a finite number between 0 and 1") from exc
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Prediction threshold must be a finite number between 0 and 1")
    return value


MEASURED_PREDICTION_COLUMNS = frozenset({
    'minor_cn',
    'purity',
    'ploidy',
    'intersect_ratio',
    'pLOH',
    'AScore',
    'cna_burden',
    *(f'CN{i}' for i in range(1, 20)),
})

SAMPLE_LEVEL_COLUMNS = (
    'purity', 'ploidy', 'AScore', 'pLOH', 'cna_burden',
    *(f'CN{i}' for i in range(1, 20)), 'age', 'gender', 'type',
)
NUMERIC_INPUT_COLUMNS = (
    'segVal', 'total_cn', *MEASURED_PREDICTION_COLUMNS,
    'age', 'gender', 'freq_Linear', 'freq_BFB', 'freq_Circular', 'freq_HR',
)


def _normalize_prediction_numbers(df):
    """Convert supplied numeric inputs before feature engineering and classification."""
    data = df.copy()
    columns = set(NUMERIC_INPUT_COLUMNS) | {
        column for column in data.columns if column.startswith('type_')
    }
    for column in sorted(columns.intersection(data.columns)):
        try:
            numeric = pd.to_numeric(data[column], errors='raise')
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{column} must contain finite numeric values: {exc}") from exc
        invalid = (numeric.notna() & ~np.isfinite(numeric)).fillna(False)
        if invalid.any():
            examples = data.loc[invalid, column].astype(str).drop_duplicates().head(5).tolist()
            raise ValueError(f"{column} must contain finite numeric values; invalid values: {examples}")
        data[column] = numeric
    return data


def _validate_sample_features(df):
    """Reject inconsistent sample-level values across gene records."""
    columns = [column for column in SAMPLE_LEVEL_COLUMNS if column in df.columns]
    columns.extend(column for column in df.columns if column.startswith('type_'))
    if not columns:
        return
    counts = df.groupby('sample', sort=False)[columns].nunique(dropna=False)
    conflicts = counts.gt(1).stack()
    conflicts = conflicts[conflicts]
    if not conflicts.empty:
        sample, column = conflicts.index[0]
        values = df.loc[df['sample'] == sample, column].drop_duplicates().head(5).tolist()
        raise ValueError(
            f"Sample-level feature {column} is inconsistent for sample {sample!r}: {values!r}"
        )

# Large models that may need downloading from GitHub Release
LARGE_MODEL_NAMES = ['tabpfn']


def _ensure_model_file(model_path: Path, auto_download: bool = True) -> Path:
    """
    Ensure model file exists, auto-download if needed for large models.

    Args:
        model_path: Expected model file path
        auto_download: Whether to auto-download if missing

    Returns:
        Actual model file path
    """
    if model_path.exists():
        return model_path

    # Check if it's a large model that needs downloading
    model_name = model_path.parent.name

    if model_name in LARGE_MODEL_NAMES and auto_download:
        logger.info(f"Large model {model_name} not found locally, attempting auto-download...")

        try:
            # Import downloader from otk_api/download
            import sys
            download_dir = model_path.parent.parent.parent / "download"
            if download_dir.exists():
                sys.path.insert(0, str(download_dir))

            from model_downloader import ensure_model

            # Download model
            downloaded_path = ensure_model(model_name, base_dir=model_path.parent.parent)
            logger.info(f"Model downloaded to: {downloaded_path}")
            return downloaded_path

        except ImportError:
            logger.warning("model_downloader module not available")
            if not auto_download:
                raise FileNotFoundError(f"Model {model_name} not found at {model_path}")
            # Try manual download instructions
            raise FileNotFoundError(
                f"Model {model_name} not found at {model_path}. "
                f"This is a large model (~275MB) that needs to be downloaded. "
                f"Please run: python otk_api/download/model_downloader.py --model {model_name}"
            )
        except Exception as e:
            logger.error(f"Auto-download failed: {e}")
            raise FileNotFoundError(
                f"Model {model_name} download failed: {e}. "
                f"Please download manually: python otk_api/download/model_downloader.py --model {model_name} --force"
            )

    # Not a large model or not auto-downloading
    raise FileNotFoundError(f"Model not found: {model_path}")


class PredictionDataset:
    """Lightweight feature dataset used for neural inference.

    This intentionally does not subclass ``torch.utils.data.Dataset``: the base
    class would force an eager ``import torch`` at module import time, which on
    macOS pulls a second OpenMP runtime into xgboost-only processes. The object
    is duck-typed and works directly with ``DataLoader``.
    """

    def __init__(self, features):
        torch = _torch()
        self.features = torch.tensor(features, dtype=torch.float32)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx]


class UnifiedPredictor:
    """
    Unified predictor for all ecDNA models.
    
    Supports:
    - XGBoost models (.pkl files)
    - Neural network models (.pth files)
    - TabPFN models (.pkl files)
    """
    
    CANCER_TYPES = [
        'BLCA', 'BRCA', 'CESC', 'COAD', 'DLBC', 'ESCA', 'GBM', 'HNSC',
        'KICH', 'KIRC', 'KIRP', 'LGG', 'LIHC', 'LUAD', 'LUSC', 'OV',
        'PRAD', 'READ', 'SARC', 'SKCM', 'STAD', 'THCA', 'UCEC', 'UVM'
    ]
    
    DEFAULT_VALUES = {
        'minor_cn': 0,
        'intersect_ratio': 1.0,
        'purity': 0.8,
        'ploidy': 2.0,
        'AScore': 10.0,
        'pLOH': 0.1,
        'cna_burden': 0.2,
        'age': 60,
        'gender': 0,
    }
    
    def __init__(self, model_path, gpu=-1, auto_download=True):
        self.model_path = Path(model_path)
        self.gpu = gpu
        self.auto_download = auto_download
        self.optimal_threshold = 0.5
        self.model = None
        self.model_type = None
        self.config = None
        self._device = None
        self.optimal_threshold = validate_prediction_threshold(self.optimal_threshold)

        # Ensure model file exists (auto-download for large models)
        self.model_path = _ensure_model_file(self.model_path, auto_download)

        # Load model
        self._load_model()

        # Load gene frequencies
        self.gene_freqs = self._load_gene_frequencies()

    @property
    def device(self):
        """Resolve the torch device lazily.

        XGBoost and TabPFN prediction never touch ``self.device``, so resolving
        it on demand keeps torch (and its OpenMP runtime) out of those
        processes entirely.
        """
        if self._device is None:
            torch = _torch()
            if torch.cuda.is_available() and self.gpu >= 0:
                self._device = torch.device(f'cuda:{self.gpu}')
                logger.info(f"Using GPU: {self.gpu}")
            else:
                self._device = torch.device('cpu')
                logger.info("Using CPU")
        return self._device
    
    def _load_model(self):
        """Load model based on file extension and path"""
        model_name = self.model_path.parent.name
        model_file = self.model_path.name
        
        # Determine model type from path/name
        if 'xgb' in model_name.lower() or 'xgb' in model_file.lower():
            self.model_type = 'xgboost'
            self._load_xgboost_model()
        elif 'tabpfn' in model_name.lower():
            self.model_type = 'tabpfn'
            self._load_tabpfn_model()
        elif model_file.endswith('.pth'):
            self.model_type = 'neural'
            self._load_neural_model()
        elif model_file.endswith('.pkl'):
            # Could be XGBoost, TabPFN, or a neural checkpoint
            self._load_pickle_model()
        else:
            raise ValueError(f"Unknown model format: {model_file}")
        
        # Load config if available
        config_path = self.model_path.parent / 'config.yml'
        if config_path.exists():
            with open(config_path, 'r') as f:
                self.config = yaml.safe_load(f)
        
        logger.info(f"Loaded {self.model_type} model from {self.model_path}")
    
    def _load_xgboost_model(self):
        """Load XGBoost model from pickle"""
        with open(self.model_path, 'rb') as f:
            data = pickle.load(f)
        
        if isinstance(data, dict):
            self.model = data.get('model', data.get('xgb_model'))
            if 'base_score' in data:
                self.model.set_param({
                    'base_score': float(data['base_score']),
                    'boost_from_average': int(data.get('boost_from_average', 1)),
                })
            self.optimal_threshold = data.get('optimal_threshold', 0.5)
            # Try to get feature_names from data, fallback to model's feature_names
            self.feature_names = data.get('feature_names', None)
            # Also check 'features' key which some models use
            if self.feature_names is None:
                self.feature_names = data.get('features', None)
            if self.feature_names is None and hasattr(self.model, 'feature_names') and self.model.feature_names:
                self.feature_names = self.model.feature_names
        else:
            self.model = data
            if hasattr(self.model, 'feature_names') and self.model.feature_names:
                self.feature_names = self.model.feature_names
        
        self.optimal_threshold = validate_prediction_threshold(self.optimal_threshold)
        logger.info(f"XGBoost model loaded, threshold: {self.optimal_threshold:.4f}")
        if self.feature_names:
            logger.info(f"Feature names: {len(self.feature_names)} features")
    
    def _load_tabpfn_model(self):
        """Load TabPFN model from pickle"""
        with open(self.model_path, 'rb') as f:
            data = pickle.load(f)
        
        if isinstance(data, dict):
            self.model = data.get('models', [])
            self.optimal_threshold = data.get('optimal_threshold', 0.5)
        else:
            self.model = data
        
        self.optimal_threshold = validate_prediction_threshold(self.optimal_threshold)
        logger.info(f"TabPFN model loaded with {len(self.model) if isinstance(self.model, list) else 1} estimators")
    
    def _load_neural_model(self):
        """Load neural network model from checkpoint"""
        torch = _torch()
        checkpoint = torch.load(self.model_path, map_location=self.device)

        self.optimal_threshold = checkpoint.get('optimal_threshold', 0.5)
        if self.optimal_threshold is not None:
            self.optimal_threshold = validate_prediction_threshold(self.optimal_threshold)
        else:
            self.optimal_threshold = 0.5

        # Try to determine model architecture from config
        config = checkpoint.get('config', {})
        model_type = config.get('model', {}).get('architecture', {}).get('type', 'Baseline')

        # Build model
        self.model = self._build_neural_model(model_type, config)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()

        logger.info(f"Neural model loaded, type: {model_type}, threshold: {self.optimal_threshold:.4f}")
    
    def _load_pickle_model(self):
        """Load model from pickle file (auto-detect type)"""
        # ``.pkl`` files come in two flavours: a ``torch.save`` zip archive
        # (neural checkpoints) and a plain pickle (XGBoost / TabPFN). Sniff the
        # magic bytes so the plain-pickle path never imports torch, which would
        # otherwise load a second OpenMP runtime alongside xgboost and corrupt
        # memory on macOS.
        if _is_torch_archive(self.model_path):
            self._load_torch_pickle_model()
            return

        with open(self.model_path, 'rb') as f:
            data = pickle.load(f)

        if isinstance(data, dict):
            if 'models' in data and isinstance(data['models'], list):
                # TabPFN
                self.model_type = 'tabpfn'
                self.model = data['models']
                self.optimal_threshold = validate_prediction_threshold(
                    data.get('optimal_threshold', 0.5)
                )
            elif 'model' in data or hasattr(data.get('model', None), 'predict'):
                # XGBoost
                self.model_type = 'xgboost'
                self.model = data.get('model', data)
                if 'base_score' in data:
                    self.model.set_param({
                        'base_score': float(data['base_score']),
                        'boost_from_average': int(data.get('boost_from_average', 1)),
                    })
                self.optimal_threshold = validate_prediction_threshold(
                    data.get('optimal_threshold', 0.5)
                )
                self.feature_names = data.get('feature_names', None)
                if self.feature_names is None:
                    self.feature_names = data.get('features', None)
            else:
                raise ValueError("Unknown pickle model format")
        else:
            # Assume XGBoost
            self.model_type = 'xgboost'
            self.model = data

        logger.info(f"Loaded {self.model_type} model from pickle")

    def _load_torch_pickle_model(self):
        """Load a neural checkpoint stored as a ``torch.save`` ``.pkl`` archive."""
        torch = _torch()
        data = torch.load(self.model_path, map_location=self.device, weights_only=False)

        if not (isinstance(data, dict) and ('model_state' in data or 'model_state_dict' in data)):
            raise ValueError(
                f"Expected a neural checkpoint with 'model_state'/'model_state_dict' in "
                f"{self.model_path}, got keys: {list(data) if isinstance(data, dict) else type(data)}"
            )

        self.model_type = 'neural'
        self.optimal_threshold = validate_prediction_threshold(data.get('optimal_threshold', 0.5))

        # Prefer config.yml (full feature/architecture config) over the
        # checkpoint-embedded config, matching the historical behaviour.
        config_path = self.model_path.parent / 'config.yml'
        if config_path.exists():
            with open(config_path, 'r') as f:
                full_config = yaml.safe_load(f)
        else:
            full_config = data.get('config', {})

        model_type = full_config.get('model', {}).get('variant', 'BaselineMLP')

        self.model = self._build_neural_model(model_type, full_config)
        state_dict = data.get('model_state', data.get('model_state_dict'))
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        logger.info(f"Loaded neural model from pickle (via torch.load), type: {model_type}")
    
    def _build_neural_model(self, model_type, config):
        """Build neural network model from config - returns the actual PyTorch model"""
        import torch.nn as nn
        from otk.models.neural_models import (
            TransformerModel, DeepResidualNet, OptimizedResidualNet, DGITSuperNet
        )
        
        # Get architecture config
        arch = config.get('model', {}).get('architecture', {})
        input_dim = arch.get('input_dim', 57)
        
        if model_type in ['Transformer', 'TransformerEcDNA']:
            hidden_dim = arch.get('hidden_dim', 128)
            num_heads = arch.get('num_heads', 4)
            num_layers = arch.get('num_layers', 3)
            dropout = arch.get('dropout', 0.3)
            return TransformerModel(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                num_layers=num_layers,
                dropout=dropout
            )
        elif model_type in ['DeepResidual', 'PrecisionFocusedEcDNA']:
            return DeepResidualNet(input_dim)
        elif model_type in ['OptimizedResidual', 'OptimizedEcDNA']:
            return OptimizedResidualNet(input_dim)
        elif model_type == 'DGITSuper':
            return DGITSuperNet(input_dim)
        elif model_type in ['Baseline', 'BaselineMLP']:
            # Simple MLP
            return nn.Sequential(
                nn.Linear(input_dim, 128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(64, 1)
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def _load_gene_frequencies(self):
        """Load precomputed gene frequencies"""
        import os
        # Find project root: otk/otk/otk_api -> otk/otk
        current = Path(__file__).resolve()
        # otk/predict/predictor.py -> otk/src/otk -> otk/src -> otk
        gene_freq_path = current.parent.parent / 'data' / 'gene_frequencies.csv'
        
        if gene_freq_path.exists():
            gene_freqs = pd.read_csv(gene_freq_path)
            gene_freq_dict = {}
            for _, row in gene_freqs.iterrows():
                gene_freq_dict[row['gene_id']] = {
                    'freq_Linear': row.get('freq_Linear', 0),
                    'freq_BFB': row.get('freq_BFB', 0),
                    'freq_Circular': row.get('freq_Circular', 0),
                    'freq_HR': row.get('freq_HR', 0)
                }
            logger.info(f"Loaded frequencies for {len(gene_freq_dict)} genes from {gene_freq_path}")
            return gene_freq_dict
        else:
            logger.warning(f"Gene frequencies file not found at {gene_freq_path}")
            return {}
    
    def prepare_features(self, df):
        """Prepare features for prediction - matches XGBNewModel.prepare_features"""
        required_input_columns = {'sample', 'gene_id'}
        missing_input = sorted(required_input_columns.difference(df.columns))
        if missing_input:
            raise ValueError(
                "Prediction input is missing required identifiers: "
                + ", ".join(missing_input)
            )
        if df[['sample', 'gene_id']].isna().any().any():
            raise ValueError("Prediction input must have nonmissing sample and gene_id values")
        if df['sample'].astype(str).str.strip().eq('').any() or df['gene_id'].astype(str).str.strip().eq('').any():
            raise ValueError("Prediction input must have nonempty sample and gene_id values")
        duplicated = df.duplicated(['sample', 'gene_id'], keep=False)
        if duplicated.any():
            examples = (
                df.loc[duplicated, ['sample', 'gene_id']]
                .drop_duplicates()
                .head(5)
                .to_dict('records')
            )
            raise ValueError(
                "Prediction input must contain one row per sample/gene pair; "
                f"duplicate examples: {examples}"
            )

        df = _normalize_prediction_numbers(df)
        _validate_sample_features(df)

        # Handle total_cn -> segVal conversion (for xgb_paper compatibility)
        if 'total_cn' in df.columns and 'segVal' not in df.columns:
            df = df.copy()
            df['segVal'] = df['total_cn']
            logger.info("Converted 'total_cn' to 'segVal' for model prediction")
        
        feature_df = pd.DataFrame()
        
        # segVal is required
        if 'segVal' not in df.columns:
            raise ValueError("segVal is a required feature but not found in input data")
        segment_copy_number = pd.to_numeric(df['segVal'], errors='coerce')
        if segment_copy_number.isna().any() or not np.isfinite(segment_copy_number.to_numpy(dtype=float)).all():
            raise ValueError("segVal must contain finite numeric total copy-number values")
        if (segment_copy_number < 0).any():
            raise ValueError("segVal must contain nonnegative total copy-number values")
        df = df.copy()
        df['segVal'] = segment_copy_number
        feature_df['segVal'] = segment_copy_number
        
        # Core features with defaults
        for f in ['minor_cn', 'purity', 'ploidy', 'pLOH', 'AScore', 'cna_burden']:
            if f in df.columns:
                feature_df[f] = df[f].fillna(self.DEFAULT_VALUES.get(f, 0))
            else:
                feature_df[f] = self.DEFAULT_VALUES.get(f, 0)
        
        # intersect_ratio defaults to 1.0
        if 'intersect_ratio' in df.columns:
            feature_df['intersect_ratio'] = df['intersect_ratio'].fillna(1.0)
        else:
            feature_df['intersect_ratio'] = 1.0
        
        # Frequency features - use gene_frequencies.csv as prior if not in input
        gene_ids = df['gene_id'] if 'gene_id' in df.columns else pd.Series(index=df.index, dtype=object)
        for f in ['freq_Linear', 'freq_BFB', 'freq_Circular', 'freq_HR']:
            gene_prior = gene_ids.map(
                lambda gene_id: self.gene_freqs.get(gene_id, {}).get(f, np.nan)
            )
            if f in df.columns:
                feature_df[f] = df[f].fillna(gene_prior).fillna(0)
            else:
                feature_df[f] = gene_prior.fillna(0)
        
        # CN signatures
        for i in range(1, 20):
            f = f'CN{i}'
            if f in df.columns:
                feature_df[f] = df[f].fillna(0)
            else:
                feature_df[f] = 0.05
        
        # Clinical
        if 'age' in df.columns:
            feature_df['age'] = df['age'].fillna(self.DEFAULT_VALUES.get('age', 60))
        else:
            feature_df['age'] = self.DEFAULT_VALUES.get('age', 60)
        if 'gender' in df.columns:
            feature_df['gender'] = df['gender'].fillna(self.DEFAULT_VALUES.get('gender', 0))
        else:
            feature_df['gender'] = self.DEFAULT_VALUES.get('gender', 0)
        
        # Cancer types (from df columns)
        for c in [col for col in df.columns if col.startswith('type_')]:
            feature_df[c] = df[c].fillna(0)
        
        # Ensure all cancer types exist
        for cancer_type in self.CANCER_TYPES:
            col_name = f'type_{cancer_type}'
            if col_name not in feature_df.columns:
                if 'type' in df.columns:
                    feature_df[col_name] = (df['type'] == cancer_type).astype(int)
                else:
                    feature_df[col_name] = 0
        
        # Feature engineering (order matches XGBNewModel)
        if 'segVal' in df.columns and 'ploidy' in df.columns:
            feature_df['cn_imbalance'] = df['segVal'] / (df['ploidy'] + 1e-6)
        else:
            feature_df['cn_imbalance'] = 0
        
        if 'minor_cn' in df.columns and 'segVal' in df.columns:
            feature_df['allele_imbalance'] = df['minor_cn'] / (df['segVal'] + 1e-6)
        else:
            feature_df['allele_imbalance'] = 0
        
        if 'cna_burden' in df.columns and 'purity' in df.columns:
            feature_df['cna_burden_adj'] = df['cna_burden'] * df['purity']
        else:
            feature_df['cna_burden_adj'] = 0
        
        if 'AScore' in df.columns and 'purity' in df.columns:
            feature_df['ascore_adj'] = df['AScore'] * df['purity']
        else:
            feature_df['ascore_adj'] = 0
        
        for f in ['freq_Circular', 'freq_BFB', 'freq_HR']:
            feature_df[f'has_{f.split("_")[1].lower()}'] = (feature_df[f] > 0).astype(int)
        
        freq_cols = ['freq_Linear', 'freq_BFB', 'freq_Circular', 'freq_HR']
        feature_df['amplicon_type_count'] = (feature_df[freq_cols] > 0).sum(axis=1)
        
        cn_cols = [f'CN{i}' for i in range(1, 20)]
        feature_df['cn_sig_diversity'] = (feature_df[cn_cols] > 0).sum(axis=1)
        feature_df['max_cn_sig'] = feature_df[cn_cols].max(axis=1)
        
        feature_df['purity_x_ploidy'] = feature_df['purity'] * feature_df['ploidy']
        
        feature_df['has_loh'] = (feature_df['pLOH'] > 0.1).astype(int)
        
        # Get feature columns from model's saved feature_names, config, or use all
        if hasattr(self, 'feature_names') and self.feature_names:
            feature_cols = self.feature_names
        elif self.config and 'data' in self.config and 'features' in self.config['data']:
            feature_cols = self.config['data']['features']
        else:
            feature_cols = [c for c in feature_df.columns if c not in ['sample', 'gene_id', 'y', 'type']]

        measured_feature_sources = {
            column: (column,)
            for column in MEASURED_PREDICTION_COLUMNS
        }
        measured_feature_sources.update({
            'cn_imbalance': ('ploidy',),
            'allele_imbalance': ('minor_cn',),
            'cna_burden_adj': ('cna_burden', 'purity'),
            'ascore_adj': ('AScore', 'purity'),
            'purity_x_ploidy': ('purity', 'ploidy'),
            'has_loh': ('pLOH',),
            'cn_sig_diversity': tuple(f'CN{i}' for i in range(1, 20)),
            'max_cn_sig': tuple(f'CN{i}' for i in range(1, 20)),
            'freq_Linear': ('gene_id',),
            'freq_BFB': ('gene_id',),
            'freq_Circular': ('gene_id',),
            'freq_HR': ('gene_id',),
            'has_circular': ('gene_id',),
            'has_bfb': ('gene_id',),
            'has_hr': ('gene_id',),
            'amplicon_type_count': ('gene_id',),
        })
        measured_sources = {
            source
            for feature in feature_cols
            for source in measured_feature_sources.get(feature, ())
        }
        missing_measured = sorted(
            source
            for source in measured_sources
            if source not in df.columns or df[source].isna().any()
        )
        if missing_measured:
            raise ValueError(
                "Prediction requires measured biological features; missing or null columns: "
                + ", ".join(missing_measured)
                + ". Use an ASCAT/FACETS/Sequenza result directory or provide these columns "
                "in the gene-level input. Defaults are not used for model-critical features."
            )

        numeric_sources = sorted(measured_sources.difference({'gene_id'}))
        for source in numeric_sources:
            numeric_values = pd.to_numeric(df[source], errors='coerce')
            if numeric_values.isna().any() or not np.isfinite(numeric_values.to_numpy(dtype=float)).all():
                raise ValueError(f"{source} must contain finite numeric values")
            df[source] = numeric_values

        bounded_features = {
            'purity': (0, 1),
            'pLOH': (0, 1),
            'cna_burden': (0, 1),
            'intersect_ratio': (0, 1),
        }
        for feature, (minimum, maximum) in bounded_features.items():
            if feature in measured_sources and (
                (df[feature] < minimum).any() or (df[feature] > maximum).any()
            ):
                raise ValueError(f"{feature} values must be between {minimum} and {maximum}")
        if 'ploidy' in measured_sources and (df['ploidy'] <= 0).any():
            raise ValueError("ploidy values must be greater than zero")
        if 'AScore' in measured_sources and (df['AScore'] < 0).any():
            raise ValueError("AScore values must be nonnegative")
        if 'minor_cn' in measured_sources and (
            (df['minor_cn'] < 0).any() or (df['minor_cn'] > df['segVal']).any()
        ):
            raise ValueError("minor_cn values must be between zero and segVal")
        signature_sources = [f'CN{i}' for i in range(1, 20) if f'CN{i}' in measured_sources]
        if signature_sources and (df[signature_sources] < 0).any().any():
            raise ValueError("CN signature exposures must be nonnegative")

        # Ensure all features exist
        for col in feature_cols:
            if col not in feature_df.columns:
                feature_df[col] = 0

        selected_features = feature_df[feature_cols]
        if selected_features.isna().any().any():
            raise ValueError("Selected model features contain missing values after feature preparation")
        prepared_features = selected_features.apply(pd.to_numeric, errors='raise').to_numpy(dtype=float)
        if not np.isfinite(prepared_features).all():
            raise ValueError("Selected model features must contain finite numeric values")
        return prepared_features.astype(np.float32), feature_cols
    
    def predict_proba(self, X, feature_names=None):
        """Predict probabilities"""
        if self.model_type == 'xgboost':
            import xgboost as xgb
            dmatrix = xgb.DMatrix(X, feature_names=feature_names)
            return self.model.predict(dmatrix)
        
        elif self.model_type == 'tabpfn':
            if isinstance(self.model, list):
                # Ensemble prediction
                probs = []
                for m in self.model:
                    probs.append(m.predict_proba(X)[:, 1])
                return np.mean(probs, axis=0)
            else:
                return self.model.predict_proba(X)[:, 1]
        
        elif self.model_type == 'neural':
            torch = _torch()
            from torch.utils.data import DataLoader

            self.model.eval()
            dataset = PredictionDataset(X)
            dataloader = DataLoader(dataset, batch_size=4096, shuffle=False)

            predictions = []
            with torch.no_grad():
                for batch in dataloader:
                    batch = batch.to(self.device)
                    outputs = self.model(batch)
                    if outputs.min() < 0 or outputs.max() > 1:
                        outputs = torch.sigmoid(outputs)
                    predictions.extend(outputs.cpu().numpy())

            return np.array(predictions).flatten()
        
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def predict(self, X, threshold=None):
        """Predict binary labels"""
        if threshold is None:
            threshold = self.optimal_threshold
        threshold = validate_prediction_threshold(threshold)
        
        probs = np.asarray(self.predict_proba(X), dtype=np.float64)
        return (probs >= threshold).astype(int)
    
    def run(self, input_data, output_path=None, threshold=None):
        """Run prediction pipeline
        
        Args:
            input_data: DataFrame or path to CSV file
            output_path: Optional path to save results
            threshold: Optional probability threshold in [0, 1]
            
        Returns:
            DataFrame with predictions
        """
        # Load data if path provided
        if isinstance(input_data, (str, Path)):
            logger.info(f"Loading data from {input_data}")
            df = pd.read_csv(input_data, dtype={"sample": str})
        else:
            df = input_data
        
        # Store original data
        original_df = _normalize_prediction_numbers(df)
        if 'total_cn' in original_df.columns and 'segVal' not in original_df.columns:
            original_df['segVal'] = original_df['total_cn']

        effective_threshold = (
            self.optimal_threshold if threshold is None else threshold
        )
        effective_threshold = validate_prediction_threshold(effective_threshold)
        
        # Prepare features
        X, feature_names = self.prepare_features(original_df)
        logger.info(f"Prepared features shape: {X.shape}")
        
        # Get probabilities
        probs = np.asarray(self.predict_proba(X, feature_names=feature_names), dtype=np.float64)
        
        # Create results
        results = pd.DataFrame()
        
        if 'sample' in original_df.columns:
            results['sample'] = original_df['sample']
        if 'gene_id' in original_df.columns:
            results['gene_id'] = original_df['gene_id']
        
        results['prediction_prob'] = probs
        results['prediction'] = (probs >= effective_threshold).astype(int)
        
        # Sample-level classification
        if 'sample' in results.columns:
            sample_classifications = {}
            sample_id_col = 'sample'
            
            for sample, group in results.groupby(sample_id_col):
                has_ecdna_cargo = any(group['prediction'] == 1)
                
                # Check segVal threshold
                has_segval_threshold = False
                sample_data = original_df[original_df[sample_id_col] == sample]
                if not sample_data.empty and 'segVal' in sample_data.columns and 'ploidy' in sample_data.columns:
                    ploidy = sample_data['ploidy'].dropna().iloc[0] if len(sample_data['ploidy'].dropna()) > 0 else 2.0
                    has_segval_threshold = any(sample_data['segVal'] > (ploidy + 2))
                
                if has_ecdna_cargo:
                    sample_classifications[sample] = 'circular'
                elif has_segval_threshold:
                    sample_classifications[sample] = 'noncircular'
                else:
                    sample_classifications[sample] = 'nofocal'
            
            results['sample_level_prediction_label'] = results[sample_id_col].map(sample_classifications)
            results['sample_level_prediction'] = results['sample_level_prediction_label'].map(
                {'nofocal': 0, 'noncircular': 1, 'circular': 2}
            )
        
        # Save results
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            results.to_csv(output_path, index=False)
            logger.info(f"Results saved to {output_path}")
        
        return results


def predict(model_path, input_path, output_dir, gpu=-1, threshold=None):
    """Run prediction using trained model"""
    predictor = UnifiedPredictor(model_path, gpu)
    
    # Load input data
    if isinstance(input_path, pd.DataFrame):
        df = input_path
    else:
        df = pd.read_csv(input_path, dtype={"sample": str})
    
    # Create output path
    output_path = Path(output_dir) / 'predictions.csv'
    
    # Run prediction
    results = predictor.run(df, output_path, threshold=threshold)
    
    return results


# Backward compatibility
class Predictor(UnifiedPredictor):
    """Backward compatible predictor class"""
    pass


class Prediction_Dataset(PredictionDataset):
    """Backward compatible dataset class"""
    pass

"""
Cross-Subject Evaluation Module
Cross-subject evaluation framework

Main features:
1. LOSO (Leave-One-Subject-Out) evaluation
2. K-fold cross-subject evaluation
3. domain shift analysis
4. subject similarity matrix
5. adaptive weights
6. statistical test report

Author: Viandanze
"""

import copy
import logging
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass, field
from pathlib import Path
from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

from ..models.eegnet import EEGNet
from ..training.transfer import (
    TransferModel, TransferConfig, TransferTrainer,
    create_transfer_model, TransferMode, FreezeStrategy,
)
from ..training.trainer import EEGDataset, set_seed
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


@dataclass
class SubjectResult:
    """
    Evaluation result of a single subject
    
    Attributes:
        subject_id: subject id
        accuracy: classification accuracy
        balanced_accuracy: balanced accuracy
        predictions: predicted labels
        labels: ground-truth labels
        probabilities: predicted probabilities
        training_samples: number of training samples
        test_samples: number of test samples
        domain_distances: distance to the other domains
    """
    subject_id: int
    accuracy: float
    balanced_accuracy: float
    predictions: np.ndarray
    labels: np.ndarray
    probabilities: Optional[np.ndarray] = None
    training_samples: int = 0
    test_samples: int = 0
    domain_distances: Optional[Dict[int, float]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to a dict"""
        return {
            'subject_id': int(self.subject_id),
            'accuracy': float(self.accuracy),
            'balanced_accuracy': float(self.balanced_accuracy),
            'training_samples': int(self.training_samples),
            'test_samples': int(self.test_samples),
        }


@dataclass
class CrossSubjectReport:
    """
    Full cross-subject evaluation report
    
    Attributes:
        results: per-subject results
        mean_accuracy: mean accuracy
        std_accuracy: standard deviation of the accuracy
        subject_similarity_matrix: subject similarity matrix
        domain_shift_analysis: domain shift analysis
        statistical_tests: statistical test results
        training_config: training configuration used
    """
    results: Dict[int, SubjectResult]
    mean_accuracy: float
    std_accuracy: float
    subject_similarity_matrix: Optional[np.ndarray] = None
    domain_shift_analysis: Optional[Dict[str, Any]] = None
    statistical_tests: Optional[Dict[str, Any]] = None
    training_config: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to a dict"""
        return {
            'mean_accuracy': float(self.mean_accuracy),
            'std_accuracy': float(self.std_accuracy),
            'n_subjects': len(self.results),
            'n_success': sum(1 for r in self.results.values() if r.accuracy > 0),
            'subject_results': {k: v.to_dict() for k, v in self.results.items()},
            'subject_similarity_matrix': (
                self.subject_similarity_matrix.tolist() 
                if self.subject_similarity_matrix is not None else None
            ),
            'domain_shift_analysis': self.domain_shift_analysis,
            'statistical_tests': self.statistical_tests,
        }
    
    def summary(self) -> str:
        """Build the summary string"""
        lines = [
            "=" * 60,
            "Cross-Subject Evaluation Report",
            "=" * 60,
            f"Number of subjects: {len(self.results)}",
            f"Mean accuracy: {self.mean_accuracy:.4f} ({self.mean_accuracy*100:.2f}%)",
            f"Std accuracy: {self.std_accuracy:.4f}",
            f"Min accuracy: {min(r.accuracy for r in self.results.values()):.4f}",
            f"Max accuracy: {max(r.accuracy for r in self.results.values()):.4f}",
            "",
            "Per-subject results:",
            "-" * 40,
        ]
        
        for subj_id in sorted(self.results.keys()):
            r = self.results[subj_id]
            lines.append(
                f"  Subject {subj_id:3d}: "
                f"Acc={r.accuracy:.4f} "
                f"(train={r.training_samples}, test={r.test_samples})"
            )
        
        return "\n".join(lines)


class CrossSubjectEvaluator:
    """
    Cross-subject evaluator
    
    Supported evaluation strategies:
    1. Leave-One-Subject-Out (LOSO)
    2. K-fold grouped by subject
    3. source domain selection
    
    Args:
        model_fn: model factory
        config: training configuration
        device: device
    """
    
    def __init__(
        self,
        model_fn: Optional[Callable] = None,
        config: Optional[TransferConfig] = None,
        device: str = "auto",
    ):
        self.config = config or TransferConfig()
        self.device = device
        
        # model factory
        if model_fn is None:
            self.model_fn = self._default_model_fn
        else:
            self.model_fn = model_fn
        
        # keep a feature extractor for the domain analysis
        self.feature_extractor = None
        
        # evaluation results
        self.results: Dict[int, SubjectResult] = {}
    
    def _default_model_fn(
        self,
        n_channels: int,
        n_times: int,
        n_classes: int,
    ) -> TransferModel:
        """Default model factory"""
        return create_transfer_model(
            n_channels=n_channels,
            n_times=n_times,
            n_classes=n_classes,
            config=self.config,
        )
    
    def _extract_features(
        self,
        X: np.ndarray,
        model: Optional[TransferModel] = None,
    ) -> np.ndarray:
        """
        Extract features
        
        Args:
            X: input data
            model: optional model used to read the feature dimension
            
        Returns:
            standardised features
        """
        if self.feature_extractor is None:
            # use a randomly initialised network to extract features
            n_channels = X.shape[1]
            n_times = X.shape[2]
            
            dummy_model = self.model_fn(n_channels, n_times, n_classes=2)
            dummy_model.to(self.device)
            dummy_model.eval()
            
            with torch.no_grad():
                if X.ndim == 3:
                    X = X[:, np.newaxis, :, :]  # add the channel axis
                X_tensor = torch.FloatTensor(X).to(self.device)
                features = dummy_model.get_features(X_tensor)
                return features.cpu().numpy()
        
        # use the trained model
        model.eval()
        with torch.no_grad():
            if X.ndim == 3:
                X = X[:, np.newaxis, :, :]
            X_tensor = torch.FloatTensor(X).to(self.device)
            features = model.get_features(X_tensor)
            return features.cpu().numpy()
    
    def loso_evaluate(
        self,
        subject_data: Dict[int, Tuple[np.ndarray, np.ndarray]],
        epochs: int = 50,
        batch_size: int = 64,
        verbose: bool = True,
    ) -> CrossSubjectReport:
        """
        Leave-One-Subject-Out evaluation
        
        Each subject is the test set in turn, the rest form the training set
        
        Args:
            subject_data: dict mapping subject id to (data, labels)
            epochs: number of epochs
            batch_size: batch size
            verbose: whether to print details
            
        Returns:
            CrossSubjectReport
        """
        subject_ids = sorted(subject_data.keys())
        n_subjects = len(subject_ids)
        
        if verbose:
            logger.info(f"LOSO evaluation: {n_subjects} subjects")
        
        self.results = {}
        
        for i, test_subject in enumerate(subject_ids):
            if verbose:
                logger.info(f"[{i+1}/{n_subjects}] Testing on subject {test_subject}")
            
            # training data (all subjects except the held-out one)
            train_subjects = [s for s in subject_ids if s != test_subject]
            
            X_train_list = []
            y_train_list = []
            
            for subj_id in train_subjects:
                X, y = subject_data[subj_id]
                X_train_list.append(X)
                y_train_list.append(y)
            
            X_train = np.concatenate(X_train_list, axis=0)
            y_train = np.concatenate(y_train_list, axis=0)
            
            # test data
            X_test, y_test = subject_data[test_subject]
            
            # build the model
            n_channels = X_train.shape[1]
            n_times = X_train.shape[2]
            n_classes = len(np.unique(y_train))
            
            model = self.model_fn(n_channels, n_times, n_classes)
            trainer = TransferTrainer(model, self.config)
            
            # build the data loader
            train_dataset = EEGDataset(X_train, y_train)
            train_loader = DataLoader(
                train_dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=0,
            )
            
            test_dataset = EEGDataset(X_test, y_test)
            test_loader = DataLoader(
                test_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=0,
            )
            
            # train
            try:
                trainer.train(train_loader, epochs=epochs)
                
                # evaluate
                eval_results = trainer.evaluate(test_loader)
                
                self.results[test_subject] = SubjectResult(
                    subject_id=test_subject,
                    accuracy=eval_results['accuracy'],
                    balanced_accuracy=balanced_accuracy_score(
                        eval_results['labels'],
                        eval_results['predictions']
                    ),
                    predictions=eval_results['predictions'],
                    labels=eval_results['labels'],
                    probabilities=eval_results.get('probabilities'),
                    training_samples=len(X_train),
                    test_samples=len(X_test),
                )
                
                if verbose:
                    logger.info(
                        f"  Subject {test_subject}: "
                        f"Acc={eval_results['accuracy']:.4f}"
                    )
                    
            except Exception as e:
                logger.error(f"Failed to evaluate subject {test_subject}: {e}")
                self.results[test_subject] = SubjectResult(
                    subject_id=test_subject,
                    accuracy=0.0,
                    balanced_accuracy=0.0,
                    predictions=np.array([]),
                    labels=y_test,
                    training_samples=len(X_train),
                    test_samples=len(X_test),
                )
        
        # summary statistics
        accuracies = [r.accuracy for r in self.results.values()]
        balanced_accs = [r.balanced_accuracy for r in self.results.values()]
        
        report = CrossSubjectReport(
            results=self.results,
            mean_accuracy=np.mean(accuracies),
            std_accuracy=np.std(accuracies),
        )
        
        # add the domain shift analysis
        report.domain_shift_analysis = self._analyze_domain_shift(subject_data)
        
        # add the statistical tests
        report.statistical_tests = self._perform_statistical_tests()
        
        if verbose:
            logger.info(f"\nLOSO Complete: Mean Acc={report.mean_accuracy:.4f} ± {report.std_accuracy:.4f}")
        
        return report
    
    def kfold_subject_evaluate(
        self,
        subject_data: Dict[int, Tuple[np.ndarray, np.ndarray]],
        n_folds: int = 5,
        epochs: int = 50,
        batch_size: int = 64,
        verbose: bool = True,
    ) -> CrossSubjectReport:
        """
        K-fold cross-subject evaluation
        
        K-fold cross-validation grouped by subject id
        
        Args:
            subject_data: dict mapping subject id to (data, labels)
            n_folds: number of folds
            epochs: number of epochs
            batch_size: batch size
            verbose: whether to print details
            
        Returns:
            CrossSubjectReport
        """
        subject_ids = sorted(subject_data.keys())
        n_subjects = len(subject_ids)
        
        if verbose:
            logger.info(f"K-fold subject evaluation: {n_folds} folds, {n_subjects} subjects")
        
        # group by subject
        kfold = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        
        self.results = {}
        fold_accuracies = []
        
        for fold, (train_idx, test_idx) in enumerate(kfold.split(subject_ids)):
            if verbose:
                logger.info(f"Fold {fold+1}/{n_folds}")
            
            # training and test subjects of this fold
            train_subjects = [subject_ids[i] for i in train_idx]
            test_subjects = [subject_ids[i] for i in test_idx]
            
            if verbose:
                logger.info(f"  Train subjects: {train_subjects}")
                logger.info(f"  Test subjects: {test_subjects}")
            
            # collect the data
            X_train_list = []
            y_train_list = []
            
            for subj_id in train_subjects:
                X, y = subject_data[subj_id]
                X_train_list.append(X)
                y_train_list.append(y)
            
            X_train = np.concatenate(X_train_list, axis=0)
            y_train = np.concatenate(y_train_list, axis=0)
            
            X_test_list = []
            y_test_list = []
            
            for subj_id in test_subjects:
                X, y = subject_data[subj_id]
                X_test_list.append(X)
                y_test_list.append(y)
            
            X_test = np.concatenate(X_test_list, axis=0)
            y_test = np.concatenate(y_test_list, axis=0)
            
            # build the model
            n_channels = X_train.shape[1]
            n_times = X_train.shape[2]
            n_classes = len(np.unique(y_train))
            
            model = self.model_fn(n_channels, n_times, n_classes)
            trainer = TransferTrainer(model, self.config)
            
            # build the data loader
            train_dataset = EEGDataset(X_train, y_train)
            train_loader = DataLoader(
                train_dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=0,
            )
            
            test_dataset = EEGDataset(X_test, y_test)
            test_loader = DataLoader(
                test_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=0,
            )
            
            # train and evaluate
            try:
                trainer.train(train_loader, epochs=epochs)
                eval_results = trainer.evaluate(test_loader)
                
                fold_acc = eval_results['accuracy']
                fold_accuracies.append(fold_acc)
                
                if verbose:
                    logger.info(f"  Fold {fold+1} accuracy: {fold_acc:.4f}")
                
                # record the result of every test subject
                start_idx = 0
                for subj_id in test_subjects:
                    _, y_subj = subject_data[subj_id]
                    n_samples = len(y_subj)
                    
                    self.results[subj_id] = SubjectResult(
                        subject_id=subj_id,
                        accuracy=eval_results['accuracy'],  # same model for the whole fold
                        balanced_accuracy=balanced_accuracy_score(
                            eval_results['labels'],
                            eval_results['predictions']
                        ),
                        predictions=eval_results['predictions'][start_idx:start_idx+n_samples],
                        labels=y_test[start_idx:start_idx+n_samples],
                        probabilities=eval_results.get('probabilities'),
                        training_samples=len(X_train),
                        test_samples=n_samples,
                    )
                    start_idx += n_samples
                    
            except Exception as e:
                logger.error(f"Fold {fold+1} failed: {e}")
                fold_accuracies.append(0.0)
        
        # summary statistics
        accuracies = [r.accuracy for r in self.results.values()]
        
        report = CrossSubjectReport(
            results=self.results,
            mean_accuracy=np.mean(accuracies),
            std_accuracy=np.std(accuracies),
        )
        
        if verbose:
            logger.info(
                f"\nK-fold Complete: Mean Acc={report.mean_accuracy:.4f} ± {report.std_accuracy:.4f}"
            )
        
        return report
    
    def compute_subject_similarity(
        self,
        subject_data: Dict[int, Tuple[np.ndarray, np.ndarray]],
        method: str = 'coral',
    ) -> Tuple[np.ndarray, List[int]]:
        """
        Compute the subject similarity matrix
        
        Similarity based on the feature distribution
        
        Args:
            subject_data: per-subject data
            method: similarity metric ('coral', 'mmd', 'euclidean')
            
        Returns:
            (similarity matrix, list of subject ids)
        """
        subject_ids = sorted(subject_data.keys())
        n_subjects = len(subject_ids)
        
        # feature statistics of every subject
        subject_stats = {}
        
        for subj_id in subject_ids:
            X, _ = subject_data[subj_id]
            
            # reduced to mean and covariance
            mean = X.mean(axis=(0, 2))  # mean per channel
            # covariance across channels
            X_flat = X.reshape(X.shape[0], -1)
            cov = np.cov(X_flat, rowvar=False)
            
            # subsample to save compute
            n_samples = min(100, X.shape[0])
            indices = np.random.choice(X.shape[0], n_samples, replace=False)
            X_sample = X[indices]
            X_sample_flat = X_sample.reshape(n_samples, -1)
            
            subject_stats[subj_id] = {
                'mean': X_sample_flat.mean(axis=0),
                'cov': np.cov(X_sample_flat, rowvar=False),
                'features': X_sample_flat,
            }
        
        # distance matrix
        distance_matrix = np.zeros((n_subjects, n_subjects))
        
        for i, subj_i in enumerate(subject_ids):
            for j, subj_j in enumerate(subject_ids):
                if i == j:
                    distance_matrix[i, j] = 0.0
                elif i < j:
                    feat_i = subject_stats[subj_i]['features']
                    feat_j = subject_stats[subj_j]['features']
                    
                    if method == 'coral':
                        # CORAL distance
                        cov_i = subject_stats[subj_i]['cov']
                        cov_j = subject_stats[subj_j]['cov']
                        dist = np.sum((cov_i - cov_j) ** 2) / 4
                    elif method == 'euclidean':
                        # euclidean distance between means
                        dist = np.linalg.norm(
                            subject_stats[subj_i]['mean'] - 
                            subject_stats[subj_j]['mean']
                        )
                    elif method == 'mmd':
                        # maximum mean discrepancy
                        dist = self._compute_mmd(
                            feat_i[:50], 
                            feat_j[:50]
                        )
                    else:
                        dist = 0.0
                    
                    distance_matrix[i, j] = dist
                    distance_matrix[j, i] = dist
        
        # turn distance into similarity (smaller distance, higher similarity)
        max_dist = distance_matrix.max()
        similarity_matrix = 1 - distance_matrix / (max_dist + 1e-6)
        
        return similarity_matrix, subject_ids
    
    def _compute_mmd(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        sigma: float = 1.0,
    ) -> float:
        """
        Compute the Maximum Mean Discrepancy (MMD)
        
        Args:
            X: source domain features
            Y: target domain features
            sigma: Gaussian kernel bandwidth
            
        Returns:
            MMD value
        """
        def gaussian_kernel(x, y, sigma):
            diff = x[:, np.newaxis, :] - y[np.newaxis, :, :]
            diff = np.sum(diff ** 2, axis=2)
            return np.exp(-diff / (2 * sigma ** 2))
        
        k_xx = gaussian_kernel(X, X, sigma).mean()
        k_yy = gaussian_kernel(Y, Y, sigma).mean()
        k_xy = gaussian_kernel(X, Y, sigma).mean()
        
        return k_xx + k_yy - 2 * k_xy
    
    def _analyze_domain_shift(
        self,
        subject_data: Dict[int, Tuple[np.ndarray, np.ndarray]],
    ) -> Dict[str, Any]:
        """
        Analyse the domain shift
        
        Domain shift statistics between subjects
        
        Args:
            subject_data: per-subject data
            
        Returns:
            domain shift analysis results
        """
        subject_ids = sorted(subject_data.keys())
        n_subjects = len(subject_ids)
        
        # domain distance of every subject pair
        distances = []
        
        for i, subj_i in enumerate(subject_ids):
            for j, subj_j in enumerate(subject_ids):
                if i < j:
                    X_i, _ = subject_data[subj_i]
                    X_j, _ = subject_data[subj_j]
                    
                    # subsample
                    n = min(50, X_i.shape[0], X_j.shape[0])
                    X_i_sample = X_i[:n].reshape(n, -1)
                    X_j_sample = X_j[:n].reshape(n, -1)
                    
                    # CORAL distance
                    dist = self._compute_mmd(X_i_sample, X_j_sample)
                    distances.append(dist)
        
        distances = np.array(distances)
        
        return {
            'mean_distance': float(distances.mean()),
            'std_distance': float(distances.std()),
            'min_distance': float(distances.min()),
            'max_distance': float(distances.max()),
            'median_distance': float(np.median(distances)),
        }
    
    def _perform_statistical_tests(
        self,
    ) -> Dict[str, Any]:
        """
        Run statistical tests
        
        Statistical significance of the cross-subject accuracy
        
        Returns:
            statistical test results
        """
        if len(self.results) < 2:
            return {}
        
        accuracies = np.array([r.accuracy for r in self.results.values()])
        
        # basic statistics
        result = {
            'n_subjects': len(accuracies),
            'mean': float(accuracies.mean()),
            'std': float(accuracies.std()),
            'median': float(np.median(accuracies)),
            'q25': float(np.percentile(accuracies, 25)),
            'q75': float(np.percentile(accuracies, 75)),
        }
        
        # one-sample t-test: significantly above chance?
        n_classes = 2  # assume binary classification
        random_level = 1.0 / n_classes
        
        if len(accuracies) > 1:
            t_stat, p_value = stats.ttest_1samp(accuracies, random_level)
            result['ttest_vs_random'] = {
                't_statistic': float(t_stat),
                'p_value': float(p_value),
                'significant': bool(p_value < 0.05),
            }
        
        # confidence interval
        if len(accuracies) > 1:
            ci = stats.t.interval(
                0.95, 
                len(accuracies) - 1, 
                loc=accuracies.mean(), 
                scale=stats.sem(accuracies)
            )
            result['confidence_interval_95'] = {
                'lower': float(ci[0]),
                'upper': float(ci[1]),
            }
        
        return result
    
    def compute_adaptive_weights(
        self,
        source_subject: int,
        target_subject: int,
        subject_data: Dict[int, Tuple[np.ndarray, np.ndarray]],
        method: str = 'domain_distance',
    ) -> Dict[int, float]:
        """
        Compute adaptive sample weights
        
        Reweight source samples by their similarity to the target domain
        
        Args:
            source_subject: source subject id
            target_subject: target subject id
            subject_data: data of all subjects
            method: weighting method
            
        Returns:
            mapping from subject id to weight
        """
        if method == 'domain_distance':
            # weights from the domain distance
            X_target, _ = subject_data[target_subject]
            target_mean = X_target.mean(axis=(0, 2))
            
            weights = {}
            total_weight = 0.0
            
            for subj_id, (X, _) in subject_data.items():
                if subj_id == target_subject:
                    continue
                
                X_mean = X.mean(axis=(0, 2))
                # smaller distance, larger weight
                distance = np.linalg.norm(X_mean - target_mean)
                weight = 1.0 / (distance + 1e-6)
                
                weights[subj_id] = weight
                total_weight += weight
            
            # normalise
            for subj_id in weights:
                weights[subj_id] /= total_weight
            
            return weights
        
        elif method == 'similarity':
            # weights from the similarity matrix
            similarity, subject_ids = self.compute_subject_similarity(
                subject_data, method='coral'
            )
            
            target_idx = subject_ids.index(target_subject)
            
            weights = {}
            for i, subj_id in enumerate(subject_ids):
                if subj_id != target_subject:
                    weights[subj_id] = max(0, similarity[target_idx, i])
            
            # normalise
            total = sum(weights.values())
            if total > 0:
                for subj_id in weights:
                    weights[subj_id] /= total
            
            return weights
        
        else:
            # uniform weights
            return {k: 1.0 for k in subject_data.keys() if k != target_subject}
    
    def generate_comparison_report(
        self,
        baseline_results: CrossSubjectReport,
        transfer_results: CrossSubjectReport,
    ) -> str:
        """
        Build the before/after transfer comparison report
        
        Args:
            baseline_results: baseline (no transfer) results
            transfer_results: transfer learning results
            
        Returns:
            formatted comparison report
        """
        lines = [
            "=" * 60,
            "Transfer Learning Comparison Report",
            "=" * 60,
            "",
            "Baseline (No Transfer):",
            f"  Mean Accuracy: {baseline_results.mean_accuracy:.4f}",
            f"  Std: {baseline_results.std_accuracy:.4f}",
            "",
            "With Transfer Learning:",
            f"  Mean Accuracy: {transfer_results.mean_accuracy:.4f}",
            f"  Std: {transfer_results.std_accuracy:.4f}",
            "",
            "Improvement:",
        ]
        
        improvement = (
            transfer_results.mean_accuracy - baseline_results.mean_accuracy
        )
        relative_improvement = (
            improvement / baseline_results.mean_accuracy * 100 
            if baseline_results.mean_accuracy > 0 else 0
        )
        
        lines.append(f"  Absolute: {improvement:+.4f}")
        lines.append(f"  Relative: {relative_improvement:+.2f}%")
        
        # per-subject comparison
        lines.extend([
            "",
            "Per-Subject Comparison:",
            "-" * 60,
            f"{'Subject':<10} {'Baseline':<12} {'Transfer':<12} {'Delta':<10}",
            "-" * 60,
        ])
        
        for subj_id in sorted(set(
            list(baseline_results.results.keys()) + 
            list(transfer_results.results.keys())
        )):
            baseline_acc = baseline_results.results.get(subj_id)
            transfer_acc = transfer_results.results.get(subj_id)
            
            if baseline_acc is not None and transfer_acc is not None:
                delta = transfer_acc.accuracy - baseline_acc.accuracy
                lines.append(
                    f"{subj_id:<10} "
                    f"{baseline_acc.accuracy:<12.4f} "
                    f"{transfer_acc.accuracy:<12.4f} "
                    f"{delta:<+10.4f}"
                )
        
        lines.append("=" * 60)
        
        return "\n".join(lines)


class DomainShiftAnalyzer:
    """
    Domain shift analyser
    
    Dedicated to the domain shift problem in cross-subject EEG data
    
    Args:
        reference_subject: reference subject (usually the cleanest recording)
    """
    
    def __init__(self, reference_subject: Optional[int] = None):
        self.reference_subject = reference_subject
        self.analysis_cache = {}
    
    def compute_distribution_stats(
        self,
        X: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """
        Compute the statistics of a data distribution
        
        Args:
            X: EEG data (n_samples, n_channels, n_times)
            
        Returns:
            dict of statistics
        """
        # per-channel statistics
        n_channels = X.shape[1]
        n_times = X.shape[2]
        
        # mean
        mean_per_channel = X.mean(axis=(0, 2))  # (n_channels,)
        
        # standard deviation
        std_per_channel = X.std(axis=(0, 2))  # (n_channels,)
        
        # power spectral density (simplified)
        # variance over time as a power proxy
        power_per_channel = (X ** 2).mean(axis=(0, 2))
        
        return {
            'mean': mean_per_channel,
            'std': std_per_channel,
            'power': power_per_channel,
            'overall_mean': X.mean(),
            'overall_std': X.std(),
        }
    
    def compare_distributions(
        self,
        X1: np.ndarray,
        X2: np.ndarray,
    ) -> Dict[str, float]:
        """
        Compare two data distributions
        
        Args:
            X1, X2: two EEG datasets
            
        Returns:
            dict of discrepancy measures
        """
        # statistics of each set
        stats1 = self.compute_distribution_stats(X1)
        stats2 = self.compute_distribution_stats(X2)
        
        # difference in means
        mean_diff = np.abs(stats1['mean'] - stats2['mean']).mean()
        
        # difference in standard deviations
        std_diff = np.abs(stats1['std'] - stats2['std']).mean()
        
        # difference in power
        power_diff = np.abs(stats1['power'] - stats2['power']).mean()
        
        # overall distribution difference (simplified)
        overall_diff = np.abs(stats1['overall_mean'] - stats2['overall_mean'])
        
        return {
            'mean_difference': float(mean_diff),
            'std_difference': float(std_diff),
            'power_difference': float(power_diff),
            'overall_difference': float(overall_diff),
            'composite_score': float(mean_diff + std_diff + power_diff),
        }
    
    def compute_covariance_distance(
        self,
        X1: np.ndarray,
        X2: np.ndarray,
    ) -> float:
        """
        Compute the distance between covariance matrices
        
        Several distance measures are used
        
        Args:
            X1, X2: two datasets
            
        Returns:
            CORAL distance
        """
        # flatten the data
        X1_flat = X1.reshape(X1.shape[0], -1)
        X2_flat = X2.reshape(X2.shape[0], -1)
        
        # subsample
        n = min(100, X1_flat.shape[0], X2_flat.shape[0])
        X1_sample = X1_flat[:n]
        X2_sample = X2_flat[:n]
        
        # covariance matrix
        cov1 = np.cov(X1_sample, rowvar=False)
        cov2 = np.cov(X2_sample, rowvar=False)
        
        # add regularisation to keep it invertible
        reg = 1e-3 * np.eye(cov1.shape[0])
        cov1 += reg
        cov2 += reg
        
        # CORAL distance
        coral_dist = np.sum((cov1 - cov2) ** 2) / 4
        
        return float(coral_dist)
    
    def analyze_all_subjects(
        self,
        subject_data: Dict[int, Tuple[np.ndarray, np.ndarray]],
    ) -> Dict[int, Dict[str, Any]]:
        """
        Analyse the distribution of every subject
        
        Args:
            subject_data: per-subject data
            
        Returns:
            per-subject analysis results
        """
        results = {}
        
        for subj_id, (X, y) in subject_data.items():
            results[subj_id] = {
                'n_samples': len(X),
                'n_channels': X.shape[1],
                'n_times': X.shape[2],
                'class_distribution': {
                    f'class_{i}': int(np.sum(y == i))
                    for i in np.unique(y)
                },
                'distribution_stats': self.compute_distribution_stats(X),
            }
        
        return results
    
    def generate_shift_report(
        self,
        subject_data: Dict[int, Tuple[np.ndarray, np.ndarray]],
    ) -> str:
        """
        Build the domain shift report
        
        Args:
            subject_data: per-subject data
            
        Returns:
            formatted report
        """
        subject_ids = sorted(subject_data.keys())
        n_subjects = len(subject_ids)
        
        lines = [
            "=" * 60,
            "Domain Shift Analysis Report",
            "=" * 60,
            f"Number of subjects: {n_subjects}",
            "",
        ]
        
        # distances of all pairs
        distances = []
        for i in range(n_subjects):
            for j in range(i + 1, n_subjects):
                subj_i, subj_j = subject_ids[i], subject_ids[j]
                X_i, _ = subject_data[subj_i]
                X_j, _ = subject_data[subj_j]
                
                dist = self.compute_covariance_distance(X_i, X_j)
                distances.append((subj_i, subj_j, dist))
        
        if distances:
            dist_values = [d[2] for d in distances]
            
            lines.extend([
                "Pairwise Domain Distances (CORAL):",
                "-" * 40,
                f"  Mean: {np.mean(dist_values):.6f}",
                f"  Std:  {np.std(dist_values):.6f}",
                f"  Min:  {np.min(dist_values):.6f}",
                f"  Max:  {np.max(dist_values):.6f}",
                "",
                "Top 5 most similar pairs:",
            ])
            
            # sort by distance
            distances_sorted = sorted(distances, key=lambda x: x[2])
            for subj_i, subj_j, dist in distances_sorted[:5]:
                lines.append(f"  ({subj_i}, {subj_j}): {dist:.6f}")
            
            lines.extend([
                "",
                "Top 5 most dissimilar pairs:",
            ])
            
            for subj_i, subj_j, dist in distances_sorted[-5:]:
                lines.append(f"  ({subj_i}, {subj_j}): {dist:.6f}")
        
        lines.append("=" * 60)
        
        return "\n".join(lines)


# torch is imported here because some functions need it
import torch

# exports
__all__ = [
    'SubjectResult',
    'CrossSubjectReport',
    'CrossSubjectEvaluator',
    'DomainShiftAnalyzer',
]

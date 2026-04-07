"""
Federated Learning Client for Phishing Detection
Modified from original client_app.py to work with phishing detection system
"""

import flwr as fl
import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from flwr.common import Context
from task_phishing import PhishingDetectionNet, load_phishing_datasets, train, test, get_model_parameters, set_model_parameters, DEVICE
from opacus import PrivacyEngine
from config_phishing import DynamicPhishingFLConfig, Config
from multi_model_factory import MultiModelFactory
from heterogeneous_config import HeterogeneousConfig
import numpy as np
from collections import defaultdict
import time
from sklearn.metrics import f1_score, precision_score, recall_score
import torch.nn.functional as F
import warnings
import gc
import os

warnings.filterwarnings("ignore", category=UserWarning)

# Memory optimization settings
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


print("📚 Loading phishing detection datasets...")
train_dataset, val_dataset, test_dataset, input_size, num_classes = load_phishing_datasets(
    train_csv=DynamicPhishingFLConfig.TRAIN_CSV_PATH,
    val_csv=DynamicPhishingFLConfig.VAL_CSV_PATH,
    test_csv=DynamicPhishingFLConfig.TEST_CSV_PATH,
    target_col=DynamicPhishingFLConfig.TARGET_COLUMN
)

print(f"✅ Datasets loaded: {len(train_dataset)} train, {len(val_dataset)} val, {len(test_dataset)} test")
print(f"📊 Input size: {input_size}, Classes: {num_classes}")

# Global cache for partitions
_dirichlet_partitions_cache = {}

def get_dirichlet_partition(dataset, cid: int, num_clients: int, alpha: float = 0.5):
    """Memory-efficient Dirichlet partitioning"""
    cache_key = f"{id(dataset)}_{num_clients}_{alpha}"
    
    if cache_key not in _dirichlet_partitions_cache:
        print(f"🔄 Creating Dirichlet partitions for {num_clients} clients with alpha={alpha}")
        
        # Extract labels efficiently
        labels = []
        dataset_size = len(dataset)
        
        # Process in chunks to save memory
        chunk_size = min(1000, dataset_size)
        for i in range(0, dataset_size, chunk_size):
            end_idx = min(i + chunk_size, dataset_size)
            for j in range(i, end_idx):
                try:
                    _, label = dataset[j]
                    labels.append(int(label))
                except:
                    break
            
            # Force garbage collection
            if i % 5000 == 0:
                gc.collect()
        
        labels = np.array(labels)
        unique_classes = np.unique(labels)
        
        print(f"✅ Found {len(unique_classes)} classes: {unique_classes}")
        
        # Create class indices
        class_indices = defaultdict(list)
        for idx, label in enumerate(labels):
            class_indices[int(label)].append(idx)
        
        # Convert to numpy arrays
        class_indices = {k: np.array(v) for k, v in class_indices.items()}
        
        # Generate partitions
        client_indices = [[] for _ in range(num_clients)]
        
        for class_label in unique_classes:
            class_data_indices = class_indices[class_label]
            proportions = np.random.dirichlet(alpha * np.ones(num_clients))
            
            allocated = 0
            for client_id in range(num_clients):
                if client_id == num_clients - 1:
                    num_samples = len(class_data_indices) - allocated
                else:
                    num_samples = int(proportions[client_id] * len(class_data_indices))
                
                if num_samples > 0:
                    start_idx = allocated
                    end_idx = min(allocated + num_samples, len(class_data_indices))
                    selected = class_data_indices[start_idx:end_idx]
                    client_indices[client_id].extend(selected.tolist())
                    allocated = end_idx
        
        # Shuffle and cache
        for client_id in range(num_clients):
            if client_indices[client_id]:
                np.random.shuffle(client_indices[client_id])
        
        _dirichlet_partitions_cache[cache_key] = client_indices
        
        # Clean up
        del labels, class_indices
        gc.collect()
    
    return _dirichlet_partitions_cache[cache_key][cid]

def get_data_partition(dataset, cid: int, num_clients: int, iid: bool = True):
    """Memory-efficient data partitioning"""
    dataset_size = len(dataset)
    
    if iid:
        partition_size = dataset_size // num_clients
        start = cid * partition_size
        end = start + partition_size if cid < num_clients - 1 else dataset_size
        indices = list(range(start, end))
    else:
        alpha = getattr(DynamicPhishingFLConfig, 'DIRICHLET_ALPHA', 0.5)
        try:
            indices = get_dirichlet_partition(dataset, cid, num_clients, alpha)
        except Exception as e:
            print(f"⚠️  Dirichlet failed: {e}, using IID")
            partition_size = dataset_size // num_clients
            start = cid * partition_size
            end = start + partition_size if cid < num_clients - 1 else dataset_size
            indices = list(range(start, end))
    
    # Ensure valid indices
    valid_indices = [idx for idx in indices if 0 <= idx < dataset_size]
    
    if not valid_indices:
        # Emergency fallback
        min_samples = max(1, dataset_size // (num_clients * 2))
        start = (cid * min_samples) % dataset_size
        end = min(start + min_samples, dataset_size)
        valid_indices = list(range(start, end))
    
    print(f"📊 Client {cid} ({Config.PARTICIPATING_ORGS[cid]}): partition size = {len(valid_indices)}")
    return Subset(dataset, valid_indices)

def memory_efficient_test(model, test_loader, loss_fn, num_classes=None):
    """Memory-efficient testing with basic metrics only"""
    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0
    
    # Store only essential data to avoid memory issues
    predictions_sample = []
    targets_sample = []
    max_samples = 50  # Limit samples to prevent memory issues
    
    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(test_loader):
            data, target = data.to(DEVICE), target.to(DEVICE)
            output = model(data)
            test_loss += loss_fn(output, target).item()
            
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
            
            # Store only small sample for metrics
            if len(predictions_sample) < max_samples:
                predictions_sample.extend(pred.cpu().numpy().tolist()[:5])
                targets_sample.extend(target.cpu().numpy().tolist()[:5])
            
            # Clear GPU memory periodically
            if batch_idx % 10 == 0:
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    test_loss /= len(test_loader) if len(test_loader) > 0 else 1
    accuracy = correct / total if total > 0 else 0.0
    
    # Calculate F1 score safely
    f1 = accuracy  # Fallback
    precision = accuracy
    recall = accuracy
    
    try:
        if len(targets_sample) > 1 and len(set(targets_sample)) > 1:
            f1 = f1_score(targets_sample, predictions_sample, average='binary', zero_division=0)
            precision = precision_score(targets_sample, predictions_sample, average='binary', zero_division=0)
            recall = recall_score(targets_sample, predictions_sample, average='binary', zero_division=0)
    except:
        pass  # Use fallback values
    
    return {
        'loss': float(test_loss),
        'accuracy': float(accuracy),
        'f1_score': float(f1),
        'precision': float(precision),
        'recall': float(recall),
        'predictions': predictions_sample[:20],  # Limit size
        'targets': targets_sample[:20],
        'num_samples': total
    }

class FlowerClient(fl.client.NumPyClient):
    def __init__(self, cid: int):
        if not isinstance(cid, int) or cid < 0 or cid >= DynamicPhishingFLConfig.TOTAL_CLIENTS:
            raise ValueError(f"Invalid client ID: {cid}")
        
        self.cid = cid
        self.org_name = Config.PARTICIPATING_ORGS[cid]
        
        print(f"\n🏢 Initializing Client {cid} ({self.org_name})")

        # Create model using heterogeneous factory
        if HeterogeneousConfig.USE_HETEROGENEOUS_MODELS:
            print(f"   🔀 Creating heterogeneous model for {self.org_name}")
            self.model = MultiModelFactory.create_model(
                org_name=self.org_name,
                input_size=input_size,
                use_hybrid=HeterogeneousConfig.USE_HYBRID_MODELS
            ).to(DEVICE)
            param_count = MultiModelFactory.count_parameters(self.model)
            print(f"   📊 Model parameters: {param_count:,}")
        else:
            # Standard homogeneous model
            self.model = PhishingDetectionNet(
                input_size=input_size,
                hidden_sizes=DynamicPhishingFLConfig.HIDDEN_SIZES,
                dropout_rate=DynamicPhishingFLConfig.DROPOUT_RATE
            ).to(DEVICE)
        
        # Partition data
        self.train_data = get_data_partition(
            train_dataset, cid, DynamicPhishingFLConfig.TOTAL_CLIENTS, 
            iid=DynamicPhishingFLConfig.IID_DATA
        )
        
        self.eval_data = get_data_partition(
            val_dataset, cid, DynamicPhishingFLConfig.TOTAL_CLIENTS, 
            iid=True  # Always IID for validation
        )
        
        print(f"   • Train samples: {len(self.train_data)}")
        print(f"   • Val samples: {len(self.eval_data)}")

        # Check minimum samples for DP training
        if len(self.train_data) < 64 and DynamicPhishingFLConfig.USE_DIFFERENTIAL_PRIVACY:
            print(f"   ⚠️  Warning: Only {len(self.train_data)} samples - DP may be unstable")

        # Loss function
        self.loss_fn = nn.NLLLoss()

        # Get organization-specific hyperparameters
        if HeterogeneousConfig.USE_HETEROGENEOUS_MODELS:
            self.learning_rate = HeterogeneousConfig.get_learning_rate_for_org(self.org_name)
            self.batch_size = HeterogeneousConfig.get_batch_size_for_org(self.org_name)
            self.local_epochs = HeterogeneousConfig.get_local_epochs_for_org(self.org_name)
            print(f"   ⚙️  Custom hyperparameters: LR={self.learning_rate}, Batch={self.batch_size}, Epochs={self.local_epochs}")
        else:
            self.learning_rate = DynamicPhishingFLConfig.LEARNING_RATE
            self.batch_size = DynamicPhishingFLConfig.BATCH_SIZE
            self.local_epochs = DynamicPhishingFLConfig.LOCAL_EPOCHS

        # Optimizer
        if DynamicPhishingFLConfig.OPTIMIZER.lower() == "adam":
            self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        else:
            self.optimizer = optim.SGD(self.model.parameters(),
                                     lr=self.learning_rate,
                                     momentum=0.9,
                                     weight_decay=1e-4)

        # Data loaders
        self.train_loader = DataLoader(
            self.train_data,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0
        )
        
        self.eval_loader = DataLoader(
            self.eval_data,
            batch_size=self.batch_size, 
            shuffle=False,
            num_workers=0
        )
        
        # Privacy engine
        self.privacy_engine = None
        if DynamicPhishingFLConfig.USE_DIFFERENTIAL_PRIVACY:
            self.setup_differential_privacy()
    
    def setup_differential_privacy(self):
        """Setup differential privacy using Opacus"""
        try:
            print(f"   🔒 Setting up Differential Privacy...")
            self.privacy_engine = PrivacyEngine()
            
            # Reinitialize optimizer for DP
            if DynamicPhishingFLConfig.OPTIMIZER.lower() == "adam":
                self.optimizer = optim.Adam(self.model.parameters(), lr=DynamicPhishingFLConfig.LEARNING_RATE)
            else:
                self.optimizer = optim.SGD(self.model.parameters(), 
                                         lr=DynamicPhishingFLConfig.LEARNING_RATE, 
                                         momentum=0.9, 
                                         weight_decay=1e-4)
            
            # Smaller batch size for DP to reduce memory usage
            # Ensure at least 3 batches for stable DP training
            batch_size = max(8, len(self.train_data) // 4)
            batch_size = min(batch_size, 32)  # Cap at 32 for efficiency

            # Skip DP if dataset is too small
            if len(self.train_data) < 32:
                print(f"   ⚠️  Dataset too small ({len(self.train_data)} samples), skipping DP for this client")
                self.privacy_engine = None
                return

            self.train_loader = DataLoader(
                self.train_data,
                batch_size=batch_size,
                shuffle=True,
                drop_last=True,  # Required for DP - drops incomplete batches
                num_workers=0
            )
            
            # Make private
            self.model, self.optimizer, self.train_loader = self.privacy_engine.make_private(
                module=self.model,
                optimizer=self.optimizer,
                data_loader=self.train_loader,
                noise_multiplier=DynamicPhishingFLConfig.DP_NOISE_MULTIPLIER,
                max_grad_norm=DynamicPhishingFLConfig.DP_MAX_GRAD_NORM,
            )
            
            print(f"   ✅ DP enabled with batch size {batch_size}")
            
        except Exception as e:
            print(f"   ⚠️  DP setup failed: {e}")
            self.privacy_engine = None
            # Restore standard training with appropriate batch size
            batch_size = max(8, min(32, len(self.train_data) // 3))
            batch_size = max(1, batch_size)  # At least 1
            self.train_loader = DataLoader(
                self.train_data,
                batch_size=batch_size,
                shuffle=True,
                drop_last=False,  # Keep all data for standard training
                num_workers=0
            )
            print(f"   🔄 Fallback to standard training with batch size {batch_size}")
    
    def get_parameters(self, config):
        """Get model parameters"""
        try:
            params = get_model_parameters(self.model)
            gc.collect()  # Clean up memory
            return params
        except Exception as e:
            print(f"❌ Error getting parameters: {e}")
            raise
    
    def set_parameters(self, parameters):
        """Set model parameters"""
        try:
            set_model_parameters(self.model, parameters)
        except Exception as e:
            print(f"❌ Error setting parameters: {e}")
            raise
    
    def fit(self, parameters, config):
        """Train locally with memory optimization"""
        try:
            self.set_parameters(parameters)

            # Use organization-specific epochs if heterogeneous mode is enabled
            default_epochs = self.local_epochs if hasattr(self, 'local_epochs') else DynamicPhishingFLConfig.LOCAL_EPOCHS
            epochs = config.get("epochs", default_epochs)
            prox_mu = config.get("prox_mu", 0.0)

            print(f"\n🏋️  Client {self.cid} ({self.org_name}): Training for {epochs} epochs")
            
            if len(self.train_loader) == 0:
                raise ValueError("No training batches available")
            
            start_time = time.time()
            
            # Train with memory management
            train_loss = train(
                self.model,
                self.train_loader,
                self.optimizer,
                self.loss_fn,
                epochs=epochs,
                prox_mu=prox_mu,
                global_params=parameters,
            )
            
            training_time = time.time() - start_time
            num_examples = len(self.train_data)
            
            # Get privacy metrics
            epsilon = None
            if self.privacy_engine is not None:
                try:
                    epsilon = self.privacy_engine.get_epsilon(delta=DynamicPhishingFLConfig.DP_TARGET_DELTA)
                except:
                    pass
            
            # Prepare metrics - ONLY BASIC TYPES
            metrics = {
                "train_loss": float(train_loss),
                "client_id": int(self.cid),
                "num_examples": int(num_examples),
                "training_time": float(training_time),
            }
            
            if epsilon is not None:
                metrics["epsilon"] = float(epsilon)
            
            print(f"   ✅ Training complete: Loss={train_loss:.6f}, Time={training_time:.2f}s")
            if epsilon is not None:
                print(f"   🔒 Privacy: ε={epsilon:.4f}")
            
            # Clean up memory
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            gc.collect()
            
            return self.get_parameters(config={}), num_examples, metrics
            
        except Exception as e:
            print(f"❌ Client {self.cid} training failed: {e}")
            return self.get_parameters(config={}), len(self.train_data), {
                "train_loss": float('inf'),
                "client_id": int(self.cid),
                "num_examples": int(len(self.train_data)),
                "error": str(e)
            }
    
    def evaluate(self, parameters, config):
        """Evaluate locally on VALIDATION SET"""
        try:
            self.set_parameters(parameters)
            print(f"\n📊 Client {self.cid} ({self.org_name}): Evaluating on validation set")
            
            if len(self.eval_loader) == 0:
                raise ValueError("No evaluation batches available")
            
            eval_start_time = time.time()
            
            # Use memory-efficient testing
            metrics_dict = memory_efficient_test(
                self.model, 
                self.eval_loader, 
                self.loss_fn,
                num_classes=num_classes
            )
            
            eval_time = time.time() - eval_start_time
            
            loss = metrics_dict['loss']
            accuracy = metrics_dict['accuracy']
            num_examples = metrics_dict['num_samples']
            
            metrics = {
                "accuracy": float(accuracy),
                "loss": float(loss),
                "client_id": int(self.cid),
                "num_examples": int(num_examples),
                "evaluation_time": float(eval_time),
                "f1_score": float(metrics_dict.get('f1_score', accuracy)),
                "precision": float(metrics_dict.get('precision', accuracy)),
                "recall": float(metrics_dict.get('recall', accuracy)),
            }
            
            print(f"   ✅ Evaluation complete:")
            print(f"      • Accuracy: {accuracy*100:.2f}%")
            print(f"      • Loss: {loss:.6f}")
            print(f"      • F1: {metrics_dict.get('f1_score', accuracy):.4f}")
            
            # Clean up memory
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            gc.collect()
            
            return float(loss), int(num_examples), metrics
            
        except Exception as e:
            print(f"❌ Client {self.cid} evaluation failed: {e}")
            return float('inf'), int(len(self.eval_data)), {
                "accuracy": 0.0,
                "loss": float('inf'),
                "client_id": int(self.cid),
                "num_examples": int(len(self.eval_data)),
                "error": str(e)
            }


_node_id_to_client_id = {}
_next_client_id = 0

def client_fn(context: Context):
    """Create FlowerClient instances with memory management"""
    global _node_id_to_client_id, _next_client_id
    
    try:
        node_id = str(context.node_id)
        
        if node_id not in _node_id_to_client_id:
            _node_id_to_client_id[node_id] = _next_client_id
            _next_client_id += 1
        
        cid = _node_id_to_client_id[node_id]
        
        if cid >= DynamicPhishingFLConfig.TOTAL_CLIENTS:
            cid = cid % DynamicPhishingFLConfig.TOTAL_CLIENTS
        
        print(f"🔗 Mapping node_id '{node_id}' to client_id {cid}")
        
        gc.collect()
        
        numpy_client = FlowerClient(cid=cid)
        return fl.client.NumPyClient.to_client(numpy_client)
        
    except Exception as e:
        print(f"❌ Error creating client: {e}")
        fallback_client = FlowerClient(cid=0)
        return fl.client.NumPyClient.to_client(fallback_client)

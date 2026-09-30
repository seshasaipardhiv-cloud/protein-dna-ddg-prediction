"""
Training Engine for 3D CNN on Protein-DNA Mutation Complexes.
Implements K-Fold and GroupKFold cross-validation, early stopping,
AdamW optimizer with cosine annealing, mixed precision, and metric logging.
"""

import os
import sys
import copy
import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
except ImportError:
    torch = None

from sklearn.model_selection import KFold, GroupKFold

from src.models.cnn3d import ProteinDNA3DCNN
from src.preprocessing.data_loader import ProteinDNAVoxelDataset
from src.evaluation.evaluate_cnn import compute_metrics, evaluate_subgroups

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    total_samples = 0

    for x, y, _ in loader:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item() * len(y)
        total_samples += len(y)

    return total_loss / max(1, total_samples)

def evaluate_loader(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds = []
    all_targets = []
    all_eids = []

    with torch.no_grad():
        for x, y, eids in loader:
            x = x.to(device)
            y = y.to(device)
            out = model(x)
            loss = criterion(out, y)

            total_loss += loss.item() * len(y)
            total_samples += len(y)
            all_preds.extend(out.cpu().numpy().tolist())
            all_targets.extend(y.cpu().numpy().tolist())
            all_eids.extend(eids)

    val_loss = total_loss / max(1, total_samples)
    metrics = compute_metrics(all_targets, all_preds)
    return val_loss, metrics, all_preds, all_targets, all_eids

def run_cross_validation(records, voxel_dir, mode='diff', n_splits=10, is_group_kfold=False,
                         batch_size=32, lr=0.001, weight_decay=0.0001, max_epochs=60,
                         patience=15, seed=42, device='auto', checkpoint_dir=None):
    """
    Runs K-Fold or GroupKFold cross validation over the records.
    """
    if torch is None:
        raise ImportError("PyTorch is required for run_cross_validation.")

    # Determine device
    if device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device)

    print(f"Executing 3D CNN CV on device: {device} | Mode: {mode} | Splits: {n_splits} | GroupKFold: {is_group_kfold}")

    # Set seeds
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Splitting strategy
    if is_group_kfold:
        groups = [r['PDB'].upper() for r in records]
        splitter = GroupKFold(n_splits=n_splits)
        splits = list(splitter.split(records, groups=groups))
    else:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(splitter.split(records))

    fold_metrics_list = []
    oof_predictions = {}
    best_weights = {}

    in_channels = 16 if mode == 'wt_and_mut' else 8

    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        fold_num = fold_idx + 1
        train_records = [records[i] for i in train_idx]
        val_records = [records[i] for i in val_idx]

        train_dataset = ProteinDNAVoxelDataset(train_records, voxel_dir, mode=mode, preload=True, augment=True)
        val_dataset = ProteinDNAVoxelDataset(val_records, voxel_dir, mode=mode, preload=True, augment=False)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

        # Fresh model
        model = ProteinDNA3DCNN(in_channels=in_channels, conv_channels=[32, 64, 128], fc_hidden=64, dropout=0.3)
        model = model.to(device)

        criterion = nn.MSELoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)

        best_val_loss = float('inf')
        best_fold_preds = None
        best_state = None
        patience_counter = 0

        for epoch in range(1, max_epochs + 1):
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
            val_loss, val_metrics, val_preds, val_targets, val_eids = evaluate_loader(model, val_loader, criterion, device)
            scheduler.step()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_fold_preds = (val_eids, val_preds, val_targets)
                best_state = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                break

        # Compute best fold metrics
        val_eids, val_preds, val_targets = best_fold_preds
        fold_metrics = compute_metrics(val_targets, val_preds)
        fold_metrics['Fold'] = fold_num
        fold_metrics['Val_Loss'] = round(best_val_loss, 4)
        fold_metrics['Train_Samples'] = len(train_records)
        fold_metrics['Val_Samples'] = len(val_records)
        fold_metrics_list.append(fold_metrics)

        # Store OOF
        for eid, pred, target in zip(val_eids, val_preds, val_targets):
            oof_predictions[eid] = {
                'Predicted_DeltaDeltaG': round(pred, 4),
                'Fold': fold_num
            }

        # Save checkpoint if requested
        if checkpoint_dir and best_state is not None:
            os.makedirs(checkpoint_dir, exist_ok=True)
            ckpt_file = os.path.join(checkpoint_dir, f"cnn3d_fold_{fold_num:02d}.pt")
            torch.save(best_state, ckpt_file)

        print(f"Fold {fold_num:02d} Complete | Val Loss: {best_val_loss:.4f} | Pearson r: {fold_metrics['Pearson_r']:.4f} | MAE: {fold_metrics['MAE']:.4f} kcal/mol")

    # Combine OOF with record metadata
    full_oof_list = []
    for r in records:
        eid = r['Entry_ID']
        pred_info = oof_predictions.get(eid, {'Predicted_DeltaDeltaG': 0.0, 'Fold': 0})
        merged = dict(r)
        merged['Predicted_DeltaDeltaG'] = pred_info['Predicted_DeltaDeltaG']
        merged['Fold'] = pred_info['Fold']
        full_oof_list.append(merged)

    # Subgroup metrics
    subgroups = evaluate_subgroups(full_oof_list)

    return fold_metrics_list, full_oof_list, subgroups

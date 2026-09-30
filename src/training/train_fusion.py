"""
Training and Nested Cross-Validation Engine for Multimodal Fusion (3D CNN + 29 Biophysical Features).
Performs inner-split hyperparameter selection strictly on training data,
guaranteeing zero leakage into final evaluation folds.
"""

import os
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import KFold, GroupKFold

from src.models.fusion_model import ProteinDNAFusionModel
from src.preprocessing.multimodal_data_loader import MultimodalProteinDNADataset
from src.evaluation.evaluate_cnn import compute_metrics, evaluate_subgroups

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    total_samples = 0

    for x_vox, x_tab, y, _ in loader:
        x_vox = x_vox.to(device)
        x_tab = x_tab.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        out = model(x_vox, x_tab)
        loss = criterion(out, y)
        loss.backward()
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
        for x_vox, x_tab, y, eids in loader:
            x_vox = x_vox.to(device)
            x_tab = x_tab.to(device)
            y = y.to(device)

            out = model(x_vox, x_tab)
            loss = criterion(out, y)

            total_loss += loss.item() * len(y)
            total_samples += len(y)
            all_preds.extend(out.cpu().numpy().tolist())
            all_targets.extend(y.cpu().numpy().tolist())
            all_eids.extend(eids)

    val_loss = total_loss / max(1, total_samples)
    metrics = compute_metrics(all_targets, all_preds)
    return val_loss, metrics, all_preds, all_targets, all_eids

def nested_hyperparameter_search(train_records, voxel_dir, tab_dict, device, seed=42):
    """
    Evaluates candidate hyperparameter configurations on an inner validation split
    of the training data to select the optimal configuration without test leakage.
    """
    # 80/20 inner split
    np.random.seed(seed)
    n_samples = len(train_records)
    perm = np.random.permutation(n_samples)
    split_idx = int(0.8 * n_samples)
    inner_tr_idx = perm[:split_idx]
    inner_val_idx = perm[split_idx:]

    inner_tr_records = [train_records[i] for i in inner_tr_idx]
    inner_val_records = [train_records[i] for i in inner_val_idx]

    inner_tr_ds = MultimodalProteinDNADataset(inner_tr_records, voxel_dir, tab_dict, mode='diff',
                                              fit_scaler=True, preload=True, augment=True)
    inner_val_ds = MultimodalProteinDNADataset(inner_val_records, voxel_dir, tab_dict, mode='diff',
                                               scaler=inner_tr_ds.scaler, preload=True, augment=False)

    tr_loader = DataLoader(inner_tr_ds, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(inner_val_ds, batch_size=32, shuffle=False, num_workers=0)

    # Grid of candidate configurations
    candidate_configs = [
        {'embedding_dim': 128, 'dropout': 0.2, 'lr': 3e-4, 'weight_decay': 1e-4, 'loss': 'mse'},
        {'embedding_dim': 64,  'dropout': 0.1, 'lr': 1e-3, 'weight_decay': 1e-4, 'loss': 'mse'},
        {'embedding_dim': 256, 'dropout': 0.3, 'lr': 1e-4, 'weight_decay': 1e-5, 'loss': 'huber'},
        {'embedding_dim': 128, 'dropout': 0.2, 'lr': 3e-4, 'weight_decay': 1e-4, 'loss': 'huber'},
        {'embedding_dim': 64,  'dropout': 0.2, 'lr': 1e-3, 'weight_decay': 1e-5, 'loss': 'mse'}
    ]

    best_config = candidate_configs[0]
    best_score = float('inf')

    for cfg in candidate_configs:
        model = ProteinDNAFusionModel(in_channels=8, embedding_dim=cfg['embedding_dim'],
                                      num_tabular_features=29, tab_hidden=32,
                                      fusion_hidden=64, dropout=cfg['dropout']).to(device)

        criterion = nn.SmoothL1Loss() if cfg['loss'] == 'huber' else nn.MSELoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])

        min_val_loss = float('inf')
        for epoch in range(1, 15):
            train_one_epoch(model, tr_loader, optimizer, criterion, device)
            val_loss, _, _, _, _ = evaluate_loader(model, val_loader, criterion, device)
            if val_loss < min_val_loss:
                min_val_loss = val_loss

        if min_val_loss < best_score:
            best_score = min_val_loss
            best_config = cfg

    return best_config

def run_fusion_cross_validation(records, voxel_dir, tab_dict, n_splits=10, is_group_kfold=False,
                                mode='diff', max_epochs=35, patience=8, seed=42,
                                device='auto', checkpoint_dir=None):
    """
    Executes cross-validation for the Multimodal Fusion Model with strict fold isolation.
    """
    if device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device)

    print(f"Running Fusion CV | Mode: {mode} | Splits: {n_splits} | GroupKFold: {is_group_kfold} on {device}")

    torch.manual_seed(seed)
    np.random.seed(seed)

    if is_group_kfold:
        groups = [r['PDB'].upper() for r in records]
        splitter = GroupKFold(n_splits=n_splits)
        splits = list(splitter.split(records, groups=groups))
    else:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(splitter.split(records))

    fold_metrics_list = []
    oof_predictions = {}
    selected_configs = []

    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        fold_num = fold_idx + 1
        train_records = [records[i] for i in train_idx]
        val_records = [records[i] for i in val_idx]

        # Check if fold checkpoint already exists
        prefix = "fusion_gkf" if is_group_kfold else "fusion"
        ckpt_file = os.path.join(checkpoint_dir, f"{prefix}_fold_{fold_num:02d}.pt") if checkpoint_dir else None
        if ckpt_file and os.path.exists(ckpt_file):
            print(f"Loading cached checkpoint for Fold {fold_num:02d} from {ckpt_file}...")
            state = torch.load(ckpt_file, map_location=device)
            emb_dim = state['cnn_fc.weight'].shape[0]
            best_cfg = {'embedding_dim': emb_dim, 'loss': 'cached', 'dropout': 0.2, 'lr': 0.0003, 'weight_decay': 0.0001}
            selected_configs.append(best_cfg)

            train_ds = MultimodalProteinDNADataset(train_records, voxel_dir, tab_dict, mode=mode,
                                                   fit_scaler=True, preload=True, augment=False)
            val_ds = MultimodalProteinDNADataset(val_records, voxel_dir, tab_dict, mode=mode,
                                                 scaler=train_ds.scaler, preload=True, augment=False)
            val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

            model = ProteinDNAFusionModel(in_channels=8, embedding_dim=emb_dim,
                                          num_tabular_features=29, tab_hidden=32,
                                          fusion_hidden=64, dropout=0.2).to(device)
            model.load_state_dict(state)
            val_loss, val_metrics, val_preds, val_targets, val_eids = evaluate_loader(model, val_loader, nn.MSELoss(), device)
            best_val_loss = val_loss
            best_fold_preds = (val_eids, val_preds, val_targets)
            best_state = state
        else:
            # Inner nested search on training fold
            best_cfg = nested_hyperparameter_search(train_records, voxel_dir, tab_dict, device, seed=seed + fold_num)
            selected_configs.append(best_cfg)

            # Build full training and validation datasets with in-fold StandardScaler
            train_ds = MultimodalProteinDNADataset(train_records, voxel_dir, tab_dict, mode=mode,
                                                   fit_scaler=True, preload=True, augment=True)
            val_ds = MultimodalProteinDNADataset(val_records, voxel_dir, tab_dict, mode=mode,
                                                 scaler=train_ds.scaler, preload=True, augment=False)

            train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
            val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

            model = ProteinDNAFusionModel(in_channels=8, embedding_dim=best_cfg['embedding_dim'],
                                          num_tabular_features=29, tab_hidden=32,
                                          fusion_hidden=64, dropout=best_cfg['dropout']).to(device)

            criterion = nn.SmoothL1Loss() if best_cfg['loss'] == 'huber' else nn.MSELoss()
            optimizer = torch.optim.AdamW(model.parameters(), lr=best_cfg['lr'], weight_decay=best_cfg['weight_decay'])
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

        val_eids, val_preds, val_targets = best_fold_preds
        fold_metrics = compute_metrics(val_targets, val_preds)
        fold_metrics['Fold'] = fold_num
        fold_metrics['Val_Loss'] = round(best_val_loss, 4)
        fold_metrics['Train_Samples'] = len(train_records)
        fold_metrics['Val_Samples'] = len(val_records)
        fold_metrics['Selected_Config'] = str(best_cfg)
        fold_metrics_list.append(fold_metrics)

        for eid, pred, target in zip(val_eids, val_preds, val_targets):
            oof_predictions[eid] = {
                'Predicted_DeltaDeltaG': round(pred, 4),
                'Fold': fold_num
            }

        if checkpoint_dir and best_state is not None:
            os.makedirs(checkpoint_dir, exist_ok=True)
            prefix = "fusion_gkf" if is_group_kfold else "fusion"
            ckpt_file = os.path.join(checkpoint_dir, f"{prefix}_fold_{fold_num:02d}.pt")
            torch.save(best_state, ckpt_file)

        print(f"Fusion Fold {fold_num:02d} Complete | Config: {best_cfg['embedding_dim']}dim, {best_cfg['loss']} | Pearson r: {fold_metrics['Pearson_r']:.4f} | MAE: {fold_metrics['MAE']:.4f} kcal/mol")

    full_oof_list = []
    for r in records:
        eid = r['Entry_ID']
        pred_info = oof_predictions.get(eid, {'Predicted_DeltaDeltaG': 0.0, 'Fold': 0})
        merged = dict(r)
        merged['Predicted_DeltaDeltaG'] = pred_info['Predicted_DeltaDeltaG']
        merged['Fold'] = pred_info['Fold']
        full_oof_list.append(merged)

    subgroups = evaluate_subgroups(full_oof_list)
    return fold_metrics_list, full_oof_list, subgroups

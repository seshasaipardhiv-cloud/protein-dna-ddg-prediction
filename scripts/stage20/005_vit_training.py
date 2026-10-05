"""
005_vit_training.py
Stage 20 Script 005: Structure-Aware ViT Training Pipeline & Loss Optimization

Features:
- Collation with dynamic padding for variable-length mutation-centered token sequences
- Normalized multi-task loss function:
  L = (1/sigma_def^2) * MSE(pred_def, y_def) +
      lambda_ca * (1/sigma_ca^2) * MSE(pred_ca, y_ca) +
      lambda_loss * BCE(logits_loss, y_loss) +
      lambda_gain * BCE(logits_gain, y_gain)
- AdamW optimizer with weight decay 1e-4
- CosineAnnealingLR scheduling
- Early stopping on validation loss / deformation MAE
- Full history recording (train loss, val loss, val MAE, val R2)
- Seed determinism for strict scientific reproducibility
"""

import sys
import copy
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr, spearmanr

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class StructuralTokenDataset(Dataset):
    def __init__(self, records, radius=8.0):
        self.records = records
        self.radius = radius

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        tok = r['tokens_by_radius'][self.radius]
        return {
            'pair_id': r['pair_id'],
            'seq_len': tok['seq_len'],
            'features': torch.tensor(tok['features'], dtype=torch.float32),
            'subtypes': torch.tensor(tok['subtypes'], dtype=torch.long),
            'roles': torch.tensor(tok['roles'], dtype=torch.long),
            'distances': torch.tensor(tok['distances'], dtype=torch.float32),
            'target_deform': float(r['TARGET_internal_deformation_8A']),
            'target_ca': float(r.get('TARGET_ca_displacement', 0.0)),
            'target_loss': float(r.get('TARGET_loss_binary', 0.0)),
            'target_gain': float(r.get('TARGET_gain_binary', 0.0)),
            'protein_family': r.get('protein_family', 'Unknown'),
            'WT_PDB': r['WT_PDB']
        }

def collate_token_batch(batch):
    B = len(batch)
    max_len = max(item['seq_len'] for item in batch)
    feat_dim = batch[0]['features'].shape[1]

    padded_features = torch.zeros(B, max_len, feat_dim, dtype=torch.float32)
    padded_subtypes = torch.zeros(B, max_len, dtype=torch.long)
    padded_roles = torch.zeros(B, max_len, dtype=torch.long)
    padded_distances = torch.zeros(B, max_len, dtype=torch.float32)
    padding_mask = torch.ones(B, max_len, dtype=torch.bool) # True = padded

    target_deform = torch.zeros(B, dtype=torch.float32)
    target_ca = torch.zeros(B, dtype=torch.float32)
    target_loss = torch.zeros(B, dtype=torch.float32)
    target_gain = torch.zeros(B, dtype=torch.float32)
    pair_ids = []

    for i, item in enumerate(batch):
        L = item['seq_len']
        padded_features[i, :L] = item['features']
        padded_subtypes[i, :L] = item['subtypes']
        padded_roles[i, :L] = item['roles']
        padded_distances[i, :L] = item['distances']
        padding_mask[i, :L] = False

        target_deform[i] = item['target_deform']
        target_ca[i] = item['target_ca']
        target_loss[i] = item['target_loss']
        target_gain[i] = item['target_gain']
        pair_ids.append(item['pair_id'])

    return {
        'features': padded_features,
        'subtypes': padded_subtypes,
        'roles': padded_roles,
        'distances': padded_distances,
        'padding_mask': padding_mask,
        'target_deform': target_deform,
        'target_ca': target_ca,
        'target_loss': target_loss,
        'target_gain': target_gain,
        'pair_ids': pair_ids
    }

def compute_multitask_loss(preds, batch, model_config='V3', loss_weights=None):
    """
    Normalized multi-task loss function.
    sigma_def ~ 0.35, sigma_ca ~ 0.80
    """
    if loss_weights is None:
        loss_weights = {
            'w_deform': 1.0,
            'w_ca': 0.5,
            'w_loss': 0.5,
            'w_gain': 0.5
        }

    sigma_def_sq = 0.35 ** 2 # ~0.1225
    sigma_ca_sq = 0.80 ** 2  # ~0.6400

    # 1. Deformation Loss (always active)
    loss_def = F.mse_loss(preds['pred_deform'], batch['target_deform']) / sigma_def_sq
    total_loss = loss_weights['w_deform'] * loss_def

    # 2. C-alpha Displacement
    if model_config in ['V1', 'V3'] and 'pred_ca' in preds:
        loss_ca = F.mse_loss(preds['pred_ca'], batch['target_ca']) / sigma_ca_sq
        total_loss = total_loss + loss_weights['w_ca'] * loss_ca

    # 3. Contact Loss & Gain
    if model_config in ['V2', 'V3'] and 'logits_loss' in preds:
        loss_loss = F.binary_cross_entropy_with_logits(preds['logits_loss'], batch['target_loss'])
        loss_gain = F.binary_cross_entropy_with_logits(preds['logits_gain'], batch['target_gain'])
        total_loss = total_loss + loss_weights['w_loss'] * loss_loss + loss_weights['w_gain'] * loss_gain

    return total_loss

def train_one_epoch(model, loader, optimizer, model_config='V3', loss_weights=None, device='cpu'):
    model.train()
    total_loss = 0.0
    for batch in loader:
        features = batch['features'].to(device)
        subtypes = batch['subtypes'].to(device)
        roles = batch['roles'].to(device)
        distances = batch['distances'].to(device)
        mask = batch['padding_mask'].to(device)

        batch_targets = {
            'target_deform': batch['target_deform'].to(device),
            'target_ca': batch['target_ca'].to(device),
            'target_loss': batch['target_loss'].to(device),
            'target_gain': batch['target_gain'].to(device)
        }

        optimizer.zero_grad()
        preds = model(features, subtypes, roles, distances, key_padding_mask=mask)
        loss = compute_multitask_loss(preds, batch_targets, model_config=model_config, loss_weights=loss_weights)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += float(loss.item()) * len(batch['target_deform'])

    return total_loss / len(loader.dataset)

def evaluate_model(model, loader, model_config='V3', device='cpu'):
    model.eval()
    all_pred_deform = []
    all_true_deform = []
    all_pred_ca = []
    all_true_ca = []
    all_prob_loss = []
    all_true_loss = []
    all_prob_gain = []
    all_true_gain = []
    all_pids = []

    with torch.no_grad():
        for batch in loader:
            features = batch['features'].to(device)
            subtypes = batch['subtypes'].to(device)
            roles = batch['roles'].to(device)
            distances = batch['distances'].to(device)
            mask = batch['padding_mask'].to(device)

            preds = model(features, subtypes, roles, distances, key_padding_mask=mask)

            all_pred_deform.extend(preds['pred_deform'].cpu().numpy())
            all_true_deform.extend(batch['target_deform'].numpy())
            all_pids.extend(batch['pair_ids'])

            if model_config in ['V1', 'V3'] and 'pred_ca' in preds:
                all_pred_ca.extend(preds['pred_ca'].cpu().numpy())
                all_true_ca.extend(batch['target_ca'].numpy())

            if model_config in ['V2', 'V3'] and 'prob_loss' in preds:
                all_prob_loss.extend(preds['prob_loss'].cpu().numpy())
                all_true_loss.extend(batch['target_loss'].numpy())
                all_prob_gain.extend(preds['prob_gain'].cpu().numpy())
                all_true_gain.extend(batch['target_gain'].numpy())

    res = {
        'pair_ids': all_pids,
        'pred_deform': np.array(all_pred_deform),
        'true_deform': np.array(all_true_deform)
    }

    if all_pred_ca:
        res['pred_ca'] = np.array(all_pred_ca)
        res['true_ca'] = np.array(all_true_ca)

    if all_prob_loss:
        res['prob_loss'] = np.array(all_prob_loss)
        res['true_loss'] = np.array(all_true_loss)
        res['prob_gain'] = np.array(all_prob_gain)
        res['true_gain'] = np.array(all_true_gain)

    # Compute continuous deformation metrics
    yt = res['true_deform']
    yp = res['pred_deform']
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp)) if np.var(yt) > 1e-8 else 0.0
    pr, _ = pearsonr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    sr, _ = spearmanr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)

    res['metrics_deform'] = {
        'mae': round(mae, 4),
        'rmse': round(rmse, 4),
        'r2': round(r2, 4),
        'pearson_r': round(float(pr), 4),
        'spearman_rho': round(float(sr), 4)
    }

    return res

def train_vit_pipeline(
    train_records,
    val_records,
    model,
    model_config='V3',
    radius=8.0,
    epochs=50,
    batch_size=16,
    lr=3e-4,
    weight_decay=1e-4,
    patience=15,
    seed=42,
    device='cpu'
):
    set_seed(seed)
    train_ds = StructuralTokenDataset(train_records, radius=radius)
    val_ds = StructuralTokenDataset(val_records, radius=radius)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_token_batch)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_token_batch)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_mae = float('inf')
    best_weights = None
    best_metrics = None
    best_epoch = 0
    history = []

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, model_config=model_config, device=device)
        scheduler.step()

        val_res = evaluate_model(model, val_loader, model_config=model_config, device=device)
        val_mae = val_res['metrics_deform']['mae']
        val_r2 = val_res['metrics_deform']['r2']
        val_pr = val_res['metrics_deform']['pearson_r']

        history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'val_mae': val_mae,
            'val_r2': val_r2,
            'val_pearson': val_pr
        })

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_weights = copy.deepcopy(model.state_dict())
            best_metrics = val_res['metrics_deform']
            best_epoch = epoch

        # Early stopping check
        if epoch - best_epoch >= patience:
            break

    # Load best weights
    if best_weights is not None:
        model.load_state_dict(best_weights)

    final_eval = evaluate_model(model, val_loader, model_config=model_config, device=device)
    return {
        'model': model,
        'best_epoch': best_epoch,
        'best_metrics': final_eval['metrics_deform'],
        'predictions': final_eval,
        'history': history
    }

if __name__ == '__main__':
    print("Stage 20 ViT training module loaded successfully.")

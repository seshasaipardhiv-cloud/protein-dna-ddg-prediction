import pandas as pd
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr

dataset_path = 'data/stage44_official/train_new.csv'
dataframex = pd.read_csv(dataset_path, low_memory=False)
print('Initial rows:', len(dataframex))

dataframex.columns = dataframex.columns.str.replace('ddg_y', 'ddg')
dataframex = dataframex.loc[(dataframex['ddg'] >= -7) & (dataframex['ddg'] <= 7)]
print('After ddg filter [-7, 7]:', len(dataframex))

dataframex = dataframex.loc[dataframex['strand_y'] == 'Double']
print('After strand_y == Double:', len(dataframex))

combo = ['37.2', '41', 'CN_mut_1', 'NP_wild_1_diff', 'ON', 'SC_wild_diff', 'StabilityGroup2_mut', 'aa:aa_x', 'diff_donor', 'helix dipole']
X = dataframex[list(combo)].values
y = dataframex.iloc[:, 29].values

print('Checking y vs dataframex["ddg"] match:', (y == dataframex['ddg'].values).all())
print('Any NaN in X?', pd.isna(X).any())
print('Any NaN in y?', pd.isna(y).any())

model = make_pipeline(StandardScaler(), SVR(C=5.0, epsilon=0.2, gamma='auto', kernel='rbf'))
model.fit(X, y)
predictions = model.predict(X)

mae = mean_absolute_error(y, predictions)
mse = mean_squared_error(y, predictions)
rmse = float(np.sqrt(mse))
r2 = r2_score(y, predictions)
corr, pval = pearsonr(y, predictions)

print(f'=== OFFICIAL MODEL ON OFFICIAL DATASET ===')
print(f'N = {len(y)}')
print(f'Pearson r = {corr:.4f} (p = {pval:.4e})')
print(f'MAE = {mae:.4f}')
print(f'RMSE = {rmse:.4f}')
print(f'R^2 = {r2:.4f}')

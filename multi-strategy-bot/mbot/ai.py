"""AI: LightGBM dự đoán lãi/lỗ kỳ vọng (đơn vị R, đã trừ phí) của từng tín hiệu."""
import lightgbm as lgb, numpy as np
PARAMS = dict(objective="regression", learning_rate=.03, num_leaves=15, min_data_in_leaf=3000, feature_fraction=.5, bagging_fraction=.5,
              bagging_freq=1, lambda_l2=50, cat_smooth=100, max_bin=63, seed=7, num_threads=1, verbose=-1)
ROUNDS = 150
def train(X, R):
    return lgb.train(PARAMS, lgb.Dataset(X, np.clip(R, -1.5, 4), categorical_feature=["strat_id", "candle_id"]), ROUNDS)

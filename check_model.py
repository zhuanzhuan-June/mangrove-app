import pickle
import pandas as pd

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

print("模型类型:", type(model))
print("期望特征数量:", model.n_features_in_)
if hasattr(model, "feature_names_in_"):
    print("特征名称:", model.feature_names_in_)
else:
    print("模型没有保存特征名称，需要你手动回忆训练时的特征列表。")
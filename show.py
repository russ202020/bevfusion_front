import json
import os

# 配置路径
# nuscenes_root = "data/Nuscenes"  # 替换为你自己的路径
# version = "v1.0-trainval"
# annotation_file = os.path.join(nuscenes_root, version, "log.json")

# # 读取 JSON 文件
# with open(annotation_file, 'r') as f:
#     annotations = json.load(f)

# # 打印总数

# print(f"Total sample annotations: {len(annotations)}\n")

# print(annotations[0])

# from nuscenes import NuScenes
# nusc = NuScenes('v1.0-trainval', '/home/zhaojin/work_dirs/bev/bevfusion/data/Nuscenes/')
# print(len(nusc.scene))  # 应该是 1000

# import pickle

# info_path = "/home/zhaojin/work_dirs/bev/bevfusion/data/Nuscenes/nuscenes_infos_train.pkl"

# with open(info_path, 'rb') as f:
#     infos = pickle.load(f)

# print(f"Loaded {len(infos)} samples.")
# print("First item keys:", infos['infos'][0])

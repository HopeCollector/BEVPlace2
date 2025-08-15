# %%
import os
import torch
import numpy as np
from tqdm import tqdm
import faiss
from REIN import REIN
from tqdm import trange
import zarr

SKIP_LEN = 200  # 防止匹配到相邻帧
MAX_DIST = 5.0
# device = torch.device("cuda")


# %% 加载模型
def load_model(weights_path):
    if not os.path.exists(weights_path):
        raise ValueError("Checkpoint path does not exist: {}".format(weights_path))

    # 加载参数
    model = REIN()
    checkpoint = torch.load(
        weights_path, map_location=lambda storage, loc: storage, weights_only=False
    )
    model.load_state_dict(checkpoint["state_dict"])
    # model = model.to(device)
    return model


# model = load_model("/ws/src/runs/Aug08_10-17-29/model_best.pth.tar").eval()


# %% 加载数据集
def load_dataset(zpath):
    imgs = zarr.open(f"{zpath}/imgs", mode="r")
    poses = zarr.open(f"{zpath}/poses", mode="r")
    return imgs, poses


# zpath = "/ws/output/data/kitti-08"
# imgs, poses = load_dataset(zpath)


# %% 推理
def interfere(model, imgs, cache_path, batchsz=128):
    # lfeats = zarr.create_array(
    #     f"{cache_path}/lfeats",
    #     shape=(imgs.shape[0], 128, imgs.shape[1], imgs.shape[2]),
    #     dtype=np.float32,
    #     overwrite=True,
    # )
    gfeats = zarr.create_array(
        f"{cache_path}/gfeats",
        shape=(imgs.shape[0], 8192),
        dtype=np.float32,
        overwrite=True,
    )
    with torch.no_grad():
        for start in trange(0, imgs.shape[0], batchsz, desc="Interferring"):
            end = min(start + batchsz, imgs.shape[0])
            timgs = torch.from_numpy(
                imgs[start:end][:, None, ...].repeat(3, 1).astype(np.float32),
                # device=device,
            )
            # _, lfeat, gfeat = model(timgs)
            _, _, gfeat = model(timgs)

            # 保存局部特征和全局特征
            # lfeats[start:end] = lfeat.numpy()
            gfeats[start : end] = gfeat.numpy()

    # 重新以只读形式打开, 防止篡改
    # lfeats = zarr.open(f"{cache_path}/lfeats", mode="r")
    gfeats = zarr.open(f"{cache_path}/gfeats", mode="r")
    # return lfeats, gfeats
    return gfeats


# %% 验证结果
def evalute_results(global_descs, poses):
    framenum = global_descs.shape[0]

    # faiss 是一个高效的相似度搜索库
    # 创建Faiss索引对象，使用L2距离（欧几里得距离）进行相似度计算
    # global_descs: 形状为 (N, D) 的numpy数组，N是图像数量，D是特征维度
    # faiss_index: IndexFlatL2对象，支持精确的L2距离搜索
    faiss_index = faiss.IndexFlatL2(global_descs.shape[1])

    # 将索引转移到GPU
    # gpu_faiss_index = faiss.index_cpu_to_all_gpus(faiss_index)

    # 将描述子装入 GPU 索引
    print("Adding descriptors to FAISS index...")
    faiss_index.add(global_descs)

    # 保存结果 (查询帧id, 匹配帧id, 匹配分数)
    results = []

    for i in tqdm(range(SKIP_LEN + 1, framenum), desc="Evaluating"):
        # 创建一个掩码，跳过与查询图像相邻的帧
        params = faiss.SearchParameters()
        params.sel = faiss.IDSelectorRange(0, i - SKIP_LEN)

        # 执行搜索，返回前10个最相似的描述子及其索引
        query_desc = global_descs[i]
        query_desc = query_desc.reshape(1, -1)  # 将查询描述子转换为二维数组
        D, I = faiss_index.search(query_desc, 1, params=params)

        if I[0][0] >= 0:
            id1 = i
            id2 = I[0][0]
            score = D[0][0]
            p1 = poses[id1]
            p2 = poses[id2]
            dist = np.linalg.norm(p1 - p2)
            iou = 1.0 if dist < MAX_DIST else 0.0
            results.append([id1, id2, score, iou])
            
    # 将结果转换为 numpy 数组
    results = np.array(results, dtype=np.float32)

    # 计算分数归一化
    max_d = np.max(results[:,2])
    min_d = np.min(results[:,2])
    results[:,2] -= min_d  # 减去最小值
    results[:,2] /= (max_d - min_d)  # 归一化
    results[:,2] = 1.0 - results[:,2]  # 反转分数

    return results


# ress = evalute_results(gfeats, poses)


# %% 测试所有数据集和序列
model = load_model("/ws/src/runs/Aug08_10-17-29/model_best.pth.tar").eval()
data_dir = "/ws/output/data"
dss = sorted(os.listdir(data_dir))
evalsets = [(8, dss[:4]), (1, dss[4:8]), (4, dss[8:12]), (2, dss[12:])]
for skl, dses in evalsets:
    for ds in dses:
        print(f"Evaluating dataset: {ds}")
        zpath = f"{data_dir}/{ds}"
        imgs, poses = load_dataset(zpath)
        imgs = imgs[::skl]  # 跳过加载的帧数
        poses = poses[::skl]  # 跳过加载的帧数
        gfeats = interfere(model, imgs, zpath, batchsz=512)
        # gfeats = zarr.open(f"{zpath}/gfeats", mode="r")
        results = evalute_results(gfeats, poses)
        results[:,:2] *= skl  # 恢复帧id
        np.savetxt(
            f"/ws/output/expr/{ds}.txt",
            results,
            header="id1,id2,score,iou",
            fmt="%d,%d,%.6f,%.6f",
        )
        zarr.create_array(
            f"{data_dir}/{ds}/results",
            data=results,
            overwrite=True,
        )
        print("=============\n")

# %% 生成用于分析的配置文件
from expr_utils.dataset import dataset_configs
import pickle

datasets = dataset_configs("/ws/output/gt")
for name, cfgs in datasets.items():
    for cfg in cfgs:
        zpath = f"/ws/output/data/{cfg['id']}"
        cfg["idx_thd"] = 100
        cfg["iou_thd"] = 0.7
        cfg["merge"] = 5.0
        cfg["data"] = f"/ws/output/data/{cfg['id']}"
        cfg["result"] = f"/ws/output/expr/{cfg['id']}.txt"
        cfg["analysis"] = f"/ws/output/analysis/{cfg['id']}.pkl"
        pickle.dump(cfg, open(cfg["analysis"], "wb"))

# %%
data_dir = "/ws/output/data"
dss = sorted(os.listdir(data_dir))
# for ds in dss:
ds = dss[-2]
# zroot = zarr.open(f"{data_dir}/{ds}", mode="r")
poses = zarr.open(f"{data_dir}/{ds}/poses", mode="r")
results = zarr.open(f"{data_dir}/{ds}/results")
dists = poses[results[:, 0].astype(int)] - poses[results[:, 1].astype(int)]
dists = np.linalg.norm(dists, axis=1)

import matplotlib.pyplot as plt

# plt.hist(
#     results[:, 2]*20,
#     bins=100,
#     range=(0, 1),
#     label=f"{ds} scores",
#     alpha=0.5,
# )

# plt.hist(
#     results[:, 3]*20,
#     bins=100,
#     range=(0, 1),
#     label=f"{ds} iou",
#     alpha=0.5,
# )

plt.hist(
    dists,
    bins=100,
    # range=(0, 20),
    label=f"{ds} dist",
    alpha=0.5,
)

# %%
from scipy.spatial import cKDTree

tree = cKDTree(poses)
check_ids = results[:, 0] > 3000

positives = 0
tp = 0
for res in results[:][check_ids]:
    id1, id2 = res[:2].astype(int)
    q_pose = poses[id1]
    idxs = tree.query_ball_point(q_pose, r=10.0)
    if len(idxs) > 0:
        positives += 1
        if id2 in idxs:
            tp += 1

print(tp / positives)

# %%
data_dir = "/ws/output/data"
dss = sorted(os.listdir(data_dir))
for ds in dss:
    zroot = zarr.open(f"{data_dir}/{ds}")
    del zroot["lfeats"]

import numpy as np

def compute_run_length_cluster_features(outages_raw, clip_val=336):
    """
    动态特征：运行长度与簇特征

    复制
    参数:
        outages_raw: ndarray, shape (T, N)，非负连续值（原始或未 log1p 前）
        clip_val: int，用于裁剪运行长度以稳定数值，默认 336

    返回:
        dyn_feats: (T, N, F_dyn) 的特征张量
        names: list[str]，对应特征名列表

    特征列表:
        0 zero_run_len             当前为 0 的连续长度（含当前时刻），若当前非零则为 0
        1 nonzero_run_len          当前为非零的连续长度，若当前为 0 则为 0
        2 time_since_last_nonzero  距离上一次非零的时间步数（当前为非零则为 0）
        3 clusters_so_far          截止当前累计出现的非零“簇”数量（连续非零段计 1 个）
        4 in_nonzero_cluster       是否处于非零簇（0/1）
        5 current_cluster_len      若处于非零簇，则为该簇内的当前长度，否则 0
        6 cluster_density_so_far   clusters_so_far / (t+1)
    """
    T, N = outages_raw.shape
    zero_run = np.zeros((T, N), dtype=np.float32)
    nonzero_run = np.zeros((T, N), dtype=np.float32)
    time_since_last_nonzero = np.zeros((T, N), dtype=np.float32)
    clusters_so_far = np.zeros((T, N), dtype=np.float32)
    in_cluster = np.zeros((T, N), dtype=np.float32)
    current_cluster_len = np.zeros((T, N), dtype=np.float32)

    # 按节点独立扫描
    for j in range(N):
        zr = 0
        nzr = 0
        last_nonzero_t = -1
        cluster_cnt = 0
        in_nz_cluster = False
        cur_cluster_len = 0

        for t in range(T):
            v = outages_raw[t, j]

            if v <= 0:
                # 当前为 0
                zr += 1
                nzr = 0
                cur_cluster_len = 0
                if in_nz_cluster:
                    in_nz_cluster = False

                zero_run[t, j] = zr
                nonzero_run[t, j] = 0
                in_cluster[t, j] = 0
                current_cluster_len[t, j] = 0
            else:
                # 当前为非零
                nzr += 1
                zr = 0
                last_nonzero_t = t

                if not in_nz_cluster:
                    in_nz_cluster = True
                    cluster_cnt += 1
                    cur_cluster_len = 1
                else:
                    cur_cluster_len += 1

                zero_run[t, j] = 0
                nonzero_run[t, j] = nzr
                in_cluster[t, j] = 1
                current_cluster_len[t, j] = cur_cluster_len

            time_since_last_nonzero[t, j] = (t - last_nonzero_t) if last_nonzero_t >= 0 else (t + 1)
            clusters_so_far[t, j] = cluster_cnt

    # 累计簇密度
    cluster_density = clusters_so_far / (np.arange(T, dtype=np.float32)[:, None] + 1.0)

    # 裁剪以稳定数值范围
    for arr in [zero_run, nonzero_run, time_since_last_nonzero, current_cluster_len]:
        np.clip(arr, 0, clip_val, out=arr)

    # 组装特征
    dyn_feats = np.stack([
        zero_run,
        nonzero_run,
        time_since_last_nonzero,
        clusters_so_far,
        in_cluster,
        current_cluster_len,
        cluster_density
    ], axis=2).astype(np.float32)

    names = [
        "zero_run_len",
        "nonzero_run_len",
        "time_since_last_nonzero",
        "clusters_so_far",
        "in_nonzero_cluster",
        "current_cluster_len",
        "cluster_density_so_far"
    ]
    return dyn_feats, names
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np



weather_feature_names = ['SBT113', 'SBT114', 'SBT123', 'SBT124', 'aod', 'bgrun', 'blh', 'cape', 'cape_1', 'cfnsf', 'cfrzr', 'cicep', 'cin', 'cnwat', 'cpofp', 'crain', 'csnow', 'd2m', 'fricv', 'frzr', 'fsr', 'gflux', 'gh', 'gh_1', 'gh_2', 'gh_3', 'gh_4', 'gh_5', 'gh_6', 'gh_7', 'gust', 'hail', 'hail_1', 'hail_2', 'hcc', 'ishf', 'lai', 'layth', 'lcc', 'lftx', 'lftx4', 'lsm', 'ltng', 'max_10si', 'mcc', 'mdens', 'mslma', 'mstav', 'orog', 'pcdb', 'plpl', 'prate', 'pres', 'pres_1', 'pres_2', 'pt', 'pwat', 'r', 'r2', 'r_1', 'refc', 'refd', 'refd_1', 'sde', 'sdlwrf', 'sdswrf', 'sdwe', 'sdwe_1', 'sh2', 'siconc', 'slhtf', 'snowc', 'sp', 'ssrun', 'sulwrf', 'suswrf', 't', 't2m', 'tcc', 'tcc_1', 'tcoli', 'tcolw', 'tp', 'u', 'u10', 'unknown', 'unknown_1', 'unknown_2', 'unknown_3', 'unknown_4', 'unknown_5', 'unknown_6', 'unknown_7', 'unknown_8', 'unknown_9', 'ustm', 'v', 'v10', 'vbdsf', 'vddsf', 'veg', 'veril', 'vgtyp', 'vis', 'vstm', 'vucsh', 'vvcsh', 'wz', 'wz_1']


# 清理后的天气特征名称 (移除unknown和零方差特征)
# 生成时间: 2025-08-31 17:03:19
# 原始特征数: 83 -> 清理后特征数: 83
weather_feature_names_cleaned = ['SBT113', 'SBT114', 'SBT123', 'SBT124', 'blh', 'cape', 'cape_1', 'cfnsf', 'cin', 'cnwat', 'd2m', 'fricv', 'frzr', 'fsr', 'gflux', 'gh', 'gh_1', 'gh_2', 'gh_3', 'gh_4', 'gh_5', 'gh_6', 'gh_7', 'gust', 'hail', 'hail_1', 'hcc', 'ishf', 'lai', 'layth', 'lcc', 'lftx', 'lftx4', 'lsm', 'max_10si', 'mcc', 'mdens', 'mslma', 'mstav', 'orog', 'pcdb', 'plpl', 'pres', 'pres_1', 'pres_2', 'pt', 'pwat', 'r', 'r2', 'r_1', 'refc', 'refd', 'refd_1', 'sde', 'sdlwrf', 'sdswrf', 'sdwe', 'sh2', 'slhtf', 'snowc', 'sp', 'sulwrf', 'suswrf', 't', 't2m', 'tcc', 'tcc_1', 'u', 'u10', 'ustm', 'v', 'v10', 'vbdsf', 'vddsf', 'veg', 'veril', 'vgtyp', 'vis', 'vstm', 'vucsh', 'vvcsh', 'wz', 'wz_1']

# 37 features
weather_feature_names_final = [
"sde","veril","sdswrf","pwat","cape_1","refc","ustm","vis","wz","veg",
"sulwrf","fsr","v","plpl","gust","pcdb","vstm","mstav","cnwat","u10",
"gh_3","mdens","mslma","lsm","SBT113","cin","cape","layth","cfnsf","r",
"wz_1","gh_1","hail_1","frzr","t2m","sdlwrf","slhtf"
]


time_feature_config_new = {
    "use_basic": True,
    "add_binary_flags": True,
    "add_trend": True,
    "seasonalities": [
    {"name":"day","period":24,"fourier_order":3},
    {"name":"week","period":24*7,"fourier_order":2},
    ],
    "add_year_fraction": False,
    "add_hour_bucket": True,   # 如果 extra_options.hour_buckets 也给了，会优先用 hour_buckets
    "holidays": ["2023-05-29","2023-06-19"],
    "extra_options": {
    "hour_buckets": [
    (0,5,"late_night"),
    (5,9,"morning"),
    (9,12,"forenoon"),
    (12,14,"noon"),
    (14,18,"afternoon"),
    (18,22,"evening"),
    (22,24,"late_evening")
    ],
    "add_week_of_month": True,
    "add_day_type": True,
    "add_friday_afternoon": True,
    "add_monday_morning": True,
    "add_holiday_distance": True,
    "max_holiday_distance": 8,
    "add_business_day": True,
    "add_hour_x_is_weekend": True
    },
    "dtype": np.float32
}

michigan_counties = {
    "26001": "Alcona County, MI",
    "26003": "Alger County, MI", 
    "26005": "Allegan County, MI",
    "26007": "Alpena County, MI",
    "26009": "Antrim County, MI",
    "26011": "Arenac County, MI",
    "26013": "Baraga County, MI",
    "26015": "Barry County, MI",
    "26017": "Bay County, MI",
    "26019": "Benzie County, MI",
    "26021": "Berrien County, MI",
    "26023": "Branch County, MI",
    "26025": "Calhoun County, MI",
    "26027": "Cass County, MI",
    "26029": "Charlevoix County, MI",
    "26031": "Cheboygan County, MI",
    "26033": "Chippewa County, MI",
    "26035": "Clare County, MI",
    "26037": "Clinton County, MI",
    "26039": "Crawford County, MI",
    "26041": "Delta County, MI",
    "26043": "Dickinson County, MI",
    "26045": "Eaton County, MI",
    "26047": "Emmet County, MI",
    "26049": "Genesee County, MI",
    "26051": "Gladwin County, MI",
    "26053": "Gogebic County, MI",
    "26055": "Grand Traverse County, MI",
    "26057": "Gratiot County, MI",
    "26059": "Hillsdale County, MI",
    "26061": "Houghton County, MI",
    "26063": "Huron County, MI",
    "26065": "Ingham County, MI",
    "26067": "Ionia County, MI",
    "26069": "Iosco County, MI",
    "26071": "Iron County, MI",
    "26073": "Isabella County, MI",
    "26075": "Jackson County, MI",
    "26077": "Kalamazoo County, MI",
    "26079": "Kalkaska County, MI",
    "26081": "Kent County, MI",
    "26083": "Keweenaw County, MI",
    "26085": "Lake County, MI",
    "26087": "Lapeer County, MI",
    "26089": "Leelanau County, MI",
    "26091": "Lenawee County, MI",
    "26093": "Livingston County, MI",
    "26095": "Luce County, MI",
    "26097": "Mackinac County, MI",
    "26099": "Macomb County, MI",
    "26101": "Manistee County, MI",
    "26103": "Marquette County, MI",
    "26105": "Mason County, MI",
    "26107": "Mecosta County, MI",
    "26109": "Menominee County, MI",
    "26111": "Midland County, MI",
    "26113": "Missaukee County, MI",
    "26115": "Monroe County, MI",
    "26117": "Montcalm County, MI",
    "26119": "Montmorency County, MI",
    "26121": "Muskegon County, MI",
    "26123": "Newaygo County, MI",
    "26125": "Oakland County, MI",
    "26127": "Oceana County, MI",
    "26129": "Ogemaw County, MI",
    "26131": "Ontonagon County, MI",
    "26133": "Osceola County, MI",
    "26135": "Oscoda County, MI",
    "26137": "Otsego County, MI",
    "26139": "Ottawa County, MI",
    "26141": "Presque Isle County, MI",
    "26143": "Roscommon County, MI",
    "26145": "Saginaw County, MI",
    "26147": "St. Clair County, MI",
    "26149": "St. Joseph County, MI",
    "26151": "Sanilac County, MI",
    "26153": "Schoolcraft County, MI",
    "26155": "Shiawassee County, MI",
    "26157": "Tuscola County, MI",
    "26159": "Van Buren County, MI",
    "26161": "Washtenaw County, MI",
    "26163": "Wayne County, MI",
    "26165": "Wexford County, MI"
}

michigan_counties_up = {
    "26003": "Alger County, MI",
    "26013": "Baraga County, MI", 
    "26033": "Chippewa County, MI",
    "26041": "Delta County, MI",
    "26043": "Dickinson County, MI",
    "26053": "Gogebic County, MI",
    "26061": "Houghton County, MI",
    "26071": "Iron County, MI",
    "26083": "Keweenaw County, MI",
    "26095": "Luce County, MI",
    "26097": "Mackinac County, MI",
    "26103": "Marquette County, MI",
    "26109": "Menominee County, MI",
    "26131": "Ontonagon County, MI",
    "26153": "Schoolcraft County, MI"
}

# 密歇根州下半岛县份（Lower Peninsula）
michigan_counties_lp = {
    "26001": "Alcona County, MI",
    "26005": "Allegan County, MI",
    "26007": "Alpena County, MI",
    "26009": "Antrim County, MI",
    "26011": "Arenac County, MI",
    "26015": "Barry County, MI",
    "26017": "Bay County, MI",
    "26019": "Benzie County, MI",
    "26021": "Berrien County, MI",
    "26023": "Branch County, MI",
    "26025": "Calhoun County, MI",
    "26027": "Cass County, MI",
    "26029": "Charlevoix County, MI",
    "26031": "Cheboygan County, MI",
    "26035": "Clare County, MI",
    "26037": "Clinton County, MI",
    "26039": "Crawford County, MI",
    "26045": "Eaton County, MI",
    "26047": "Emmet County, MI",
    "26049": "Genesee County, MI",
    "26051": "Gladwin County, MI",
    "26055": "Grand Traverse County, MI",
    "26057": "Gratiot County, MI",
    "26059": "Hillsdale County, MI",
    "26063": "Huron County, MI",
    "26065": "Ingham County, MI",
    "26067": "Ionia County, MI",
    "26069": "Iosco County, MI",
    "26073": "Isabella County, MI",
    "26075": "Jackson County, MI",
    "26077": "Kalamazoo County, MI",
    "26079": "Kalkaska County, MI",
    "26081": "Kent County, MI",
    "26085": "Lake County, MI",
    "26087": "Lapeer County, MI",
    "26089": "Leelanau County, MI",
    "26091": "Lenawee County, MI",
    "26093": "Livingston County, MI",
    "26099": "Macomb County, MI",
    "26101": "Manistee County, MI",
    "26105": "Mason County, MI",
    "26107": "Mecosta County, MI",
    "26111": "Midland County, MI",
    "26113": "Missaukee County, MI",
    "26115": "Monroe County, MI",
    "26117": "Montcalm County, MI",
    "26119": "Montmorency County, MI",
    "26121": "Muskegon County, MI",
    "26123": "Newaygo County, MI",
    "26125": "Oakland County, MI",
    "26127": "Oceana County, MI",
    "26129": "Ogemaw County, MI",
    "26133": "Osceola County, MI",
    "26135": "Oscoda County, MI",
    "26137": "Otsego County, MI",
    "26139": "Ottawa County, MI",
    "26141": "Presque Isle County, MI",
    "26143": "Roscommon County, MI",
    "26145": "Saginaw County, MI",
    "26147": "St. Clair County, MI",
    "26149": "St. Joseph County, MI",
    "26151": "Sanilac County, MI",
    "26155": "Shiawassee County, MI",
    "26157": "Tuscola County, MI",
    "26159": "Van Buren County, MI",
    "26161": "Washtenaw County, MI",
    "26163": "Wayne County, MI",
    "26165": "Wexford County, MI"
}



@dataclass
class TrainConfig:
    # ------------- 数据 & 基础 ----------------
    data_path: str = "data/train.nc"
    adj_path: str = "code/src/graph/michigan_adjacency_distance_matrix.txt"
    selected_features: List[str] = field(default_factory=list)  # 38 weather features（空=使用全部在 extract_arrays 指定的）
    use_outage_as_feature: bool = True
    add_tracked_as_feature: bool = True
    use_time_encoding: bool = True

    input_len: int = 168
    pred_len: int = 24
    horizon_list: List[int] = field(default_factory=lambda: [24, 48])

    batch_size: int = 16
    num_epochs: int = 50
    lr: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip: float = 5.0
    seed: int = 42
    device: str = "cuda"
    num_workers: int = 4


    # 空间特征相关参数
    adj_path: Optional[str] = None
    distance_decay: float = 0.1
    distance_alpha: float = 1.0
    add_self_loop: bool = True
    normalize_adj: bool = True
    
    # XGBoost参数
    max_depth: int = 6
    learning_rate: float = 0.1
    n_estimators: int = 2000
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_weight: int = 3
    reg_alpha: float = 0.1
    reg_lambda: float = 1.0
    gamma: float = 0.1
    early_stopping_rounds: int = 100


    # ------------- 任务设置 ----------------
    decoder_type: str = "direct"  # direct | autoregressive（仅 STGNN / 未来 AR Patch 扩展）
    ar_teacher_forcing: float = 0.5
    ar_teacher_forcing_decay: float = 0.98

    # ------------- 图设置（STGNN 用） ----------
    distance_decay: str = "exp"   # exp | inv
    distance_alpha: float = 50.0
    add_self_loop: bool = True
    normalize_adj: bool = True

    # ------------- 目标与特征缩放 --------------
    log1p_outage: bool = True
    standardize_features: bool = True

    # ------------- 公共保存/日志 --------------
    save_dir: str = "outputs"
    model_name: str = "st_gnn_lstm"   # st_gnn_lstm | patchtst
    print_every: int = 50
    eval_every: int = 1
    early_stop_patience: int = 20
    model_size: str = "base"          # base | medium | large | xlarge

    # ==================================================
    #  STGNN LSTM（保持原字段） 
    # ==================================================
    lstm_hidden_dim: int = 128
    lstm_layers: int = 1
    graph_hidden_dim: int = 128
    graph_layers: int = 2
    graph_activation: str = "relu"
    graph_dropout: float = 0.2

    # ==================================================
    #  PatchTST 专属超参
    # ==================================================
    patch_len: int = 24
    patch_stride: int = 12
    tst_d_model: int = 128
    tst_depth: int = 4
    tst_heads: int = 8
    tst_ffn_ratio: float = 4.0
    tst_dropout: float = 0.1
    tst_use_cls: bool = True
    tst_use_county_emb: bool = True
    tst_use_hurdle: bool = False
    hurdle_lambda: float = 0.7   # 仅当 use_hurdle=True
    # 可选：tail bias 校正策略标志
    use_tail_bias_correction: bool = False
    tail_q: float = 0.9   # 分位阈值
    tail_a: float = 1.05  # 线性校正 a
    tail_b: float = 0.0   # 线性校正 b

    # ==================================================
    #  可扩展：通用 dropout / 正则开关（留以后）
    # ==================================================
    # global_dropout: Optional[float] = None

    # ==================================================
    #  模型规模自适应（同时为二者设置）
    # ==================================================
    def apply_model_size(self):
        name = self.model_size.lower()
        if name == "base":
            # STGNN
            self.lstm_hidden_dim = 128
            self.lstm_layers = 1
            self.graph_hidden_dim = 128
            self.graph_layers = 1
            self.graph_dropout = 0.1
            # PatchTST
            self.tst_d_model = 128
            self.tst_depth = 4
            self.tst_heads = 8
            self.tst_ffn_ratio = 4.0
            self.tst_dropout = 0.1
        elif name == "medium":
            self.lstm_hidden_dim = 256
            self.lstm_layers = 2
            self.graph_hidden_dim = 256
            self.graph_layers = 3
            self.graph_dropout = 0.15
            self.tst_d_model = 192
            self.tst_depth = 5
            self.tst_heads = 8
            self.tst_ffn_ratio = 4.0
            self.tst_dropout = 0.15
        elif name == "large":
            self.lstm_hidden_dim = 384
            self.lstm_layers = 2
            self.graph_hidden_dim = 384
            self.graph_layers = 3
            self.graph_dropout = 0.2
            self.tst_d_model = 256
            self.tst_depth = 6
            self.tst_heads = 8
            self.tst_ffn_ratio = 4.0
            self.tst_dropout = 0.2
        elif name == "xlarge":
            self.lstm_hidden_dim = 512
            self.lstm_layers = 3
            self.graph_hidden_dim = 512
            self.graph_layers = 4
            self.graph_dropout = 0.25
            self.tst_d_model = 320
            self.tst_depth = 8
            self.tst_heads = 10
            self.tst_ffn_ratio = 4.0
            self.tst_dropout = 0.25
        else:
            raise ValueError(f"Unknown model_size {self.model_size}")

    # ==================================================
    #  辅助方法
    # ==================================================
    def is_graph_model(self) -> bool:
        return self.model_name.lower() in ("st_gnn_lstm", "stgnn", "st_gnn")

    def is_patch_model(self) -> bool:
        return self.model_name.lower() in ("patchtst", "patch_tst", "tst")

    def show_summary(self):
        fields = {
            "model_name": self.model_name,
            "model_size": self.model_size,
            "input_len": self.input_len,
            "pred_len": self.pred_len,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "decoder_type": self.decoder_type
        }
        if self.is_graph_model():
            fields.update({
                "lstm_hidden_dim": self.lstm_hidden_dim,
                "graph_hidden_dim": self.graph_hidden_dim,
                "graph_layers": self.graph_layers
            })
        if self.is_patch_model():
            fields.update({
                "patch_len": self.patch_len,
                "patch_stride": self.patch_stride,
                "tst_d_model": self.tst_d_model,
                "tst_depth": self.tst_depth,
                "tst_heads": self.tst_heads
            })
        return fields
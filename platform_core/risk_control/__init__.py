"""Shared CSTR numerical model and live control services."""

DNN_TRAINING_TITLE = "风险场景下控制系统智能模型训练算法"
DNN_CONTROL_TITLE = "风险场景下智能模型优化控制算法"
SCSC_TITLE = "多变量过程简单相关自愈控制(SCSC)"
CCSC_TITLE = "多变量过程典型相关自愈控制(CCSC)"
FDI_TITLE = "虚假数据注入下的自适应控制"
REPLAY_TITLE = "重放攻击下的自适应控制"

RISK_MENU = (
    ("risk-overview", "综合仿真展示"),
    ("dnn-training", DNN_TRAINING_TITLE),
    ("dnn-mpc", DNN_CONTROL_TITLE),
    ("self-healing-scsc", SCSC_TITLE),
    ("self-healing-ccsc", CCSC_TITLE),
    ("fdi", FDI_TITLE),
    ("replay", REPLAY_TITLE),
)
NAVIGATION = tuple(title for _, title in RISK_MENU)
STAGES = (DNN_TRAINING_TITLE, DNN_CONTROL_TITLE)

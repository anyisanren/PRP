# resnet34_finetune.py

# 继承基础配置
_base_ = [
    'mmpretrain::resnet/resnet34_8xb32_in1k.py',
]

# ================= 1. 模型设置  =================
model = dict(
    # 修改 backbone 以使用 torchvision 的预训练权重
    backbone=dict(
        init_cfg=dict(
            type='Pretrained',
            checkpoint='torchvision://resnet34',
        )
    ),
    head=dict(
        num_classes=2,
        topk=(1, )
    )
)

# ================= 2. 数据处理流水线 =================
bgr_mean = [103.53, 116.28, 123.675]
bgr_std = [57.375, 57.12, 58.395]

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='RandomCrop', crop_size=224),
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='PackInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='CenterCrop', crop_size=224),
    dict(type='PackInputs'),
]

# ================= 3. 数据集设置 =================
data_root = r'D:\download\PRP\PRP\data\dataset'

# 训练集加载器
train_dataloader = dict(
    batch_size=32,
    num_workers=4,
    dataset=dict(
        _delete_=True,
        type='CustomDataset',
        data_root=data_root,
        ann_file='',
        data_prefix='train',
        pipeline=train_pipeline,
    )
)

# 验证集加载器
val_dataloader = dict(
    batch_size=32,
    num_workers=4,
    dataset=dict(
        _delete_=True,
        type='CustomDataset',
        data_root=data_root,
        ann_file='',
        data_prefix='val',
        pipeline=test_pipeline,
    )
)

# 测试集加载器 (修改为指向 test 文件夹)
test_dataloader = dict(
    batch_size=32,
    num_workers=4,
    dataset=dict(
        _delete_=True,
        type='CustomDataset',
        data_root=data_root,
        ann_file='',
        data_prefix='test',
        pipeline=test_pipeline,
    )
)

# 评估指标
val_evaluator = dict(type='Accuracy', topk=(1, ))
test_evaluator = val_evaluator

# ================= 4. 运行设置 =================

# 设为 None，因为我们使用了 backbone 的 init_cfg 来加载权重
load_from = None

# 优化器设置 (SGD, 学习率 0.01)
optim_wrapper = dict(
    optimizer=dict(type='SGD', lr=0.01, momentum=0.9, weight_decay=0.0001)
)

# 训练策略: 跑 50 个 epoch，每个 epoch 验证一次
train_cfg = dict(by_epoch=True, max_epochs=50, val_interval=1)

# 日志和权重保存配置
default_hooks = dict(
    # 每 5 个 epoch 保存一次权重，最多保留最新的 3 个
    checkpoint=dict(type='CheckpointHook', interval=5, max_keep_ckpts=3),
    # 每 10 个 batch 打印一次日志
    logger=dict(type='LoggerHook', interval=10),
)
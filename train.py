# train.py
import os
from mmengine.config import Config
from mmengine.runner import Runner
import mmpretrain
from mmpretrain.utils import register_all_modulesregister_all_modules(init_default_scope=False)

def main():
    # 1. 读取我们刚才写的配置文件
    cfg = Config.fromfile('resnet34_finetune.py')

    # 2. 设置工作目录 (日志和模型保存位置)
    cfg.work_dir = './work_dirs/resnet34_finetune'

    # 3. 创建 Runner
    runner = Runner.from_cfg(cfg)

    # 4. 开始训练
    runner.train()


if __name__ == '__main__':
    main()
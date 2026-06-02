# SPC_MIQL_Airocking 项目说明

## 训练入口
训练代码入口位于：`SPC_MIQL_Airocking/Airdocking/train/states/train_ours.py`，运行该脚本即可开始训练。

## 环境代码
对接任务的环境代码位于 `Airdocking` 文件夹下：`SPC_MIQL_Airocking/Airdocking/`。

## 专家数据
专家数据获取及处理代码：`SPC_MIQL_Airocking/Airdocking/train/states/expert_dataset.py`。注意：当前对接专家数据存储在服务器对应路径下，请确保运行环境可访问。

## 测试方式
### 1. 直接测试训练好的模型
脚本路径：`SPC_MIQL_Airocking/Airdocking/test/test_airdocking.py`
### 2. 测试转换为 Nano 可运行的模型
脚本路径：`SPC_MIQL_Airocking/Airdocking/test_real/test_airdocking_real.py`

## 说明
- 所有路径相对于项目根目录 `SPC_MIQL_Airocking/`
- 请配置好 Conda 环境并安装依赖
- 训练/测试前确认专家数据路径配置正确
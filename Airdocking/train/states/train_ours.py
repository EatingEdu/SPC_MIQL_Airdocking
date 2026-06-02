#! /usr/bin/env python
import os
pid = os.getpid()
print(f"当前进程的pid为 {pid}")
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.5"

import sys
import pdb
import shutil 
import inspect
sys.path.append("../../../Airdocking/raisim_airdocking")
sys.path.append("../../../")
from env_air_sb3.env_params import rew_coeff_sou
from Airdocking.train.states.configs.Airdocking_env import *
from Airdocking.train.states.expert_dataset import *
#import dmcgym
import gym
import tqdm
import wandb
from functools import reduce
from absl import app, flags
from ml_collections import config_flags
import numpy as np
#from off_on_data import *

# MIQLLearner Algotithm is our function 
from jaxrl5.agents import SACLearner, TD3Learner, ALIGNIQLLearner, IQLLearner, BCLearner, PixelBCLearner, MIQLLearner, MSIQLLearner 
from jaxrl5.data import ReplayBuffer
from jaxrl5.data.d4rl_datasets import D4RLDataset, mergeDataset
from jaxrl5.evaluation import evaluate, evaluate_for_norm_env
from jaxrl5.wrappers import wrap_gym, wrap_gym_episode
from jaxrl5.wrappers.wandb_video import WANDBVideo

FLAGS = flags.FLAGS

flags.DEFINE_string("project_name", "jaxrl5_online_0322", "wandb project name.")
flags.DEFINE_string("env_name", "AirDocking-v8", "Environment name.")
flags.DEFINE_string("save_dir", "./2026/0503/test", "the model path of the ")

flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_integer("eval_episodes", 10, "Number of episodes used for evaluation.")
flags.DEFINE_integer("log_interval", 1000, "Logging interval.")
flags.DEFINE_integer("eval_interval", 1000, "Eval interval.")
flags.DEFINE_integer("batch_size", 1024, "Mini batch size.")
flags.DEFINE_integer("online_capacity", 2048, "the sieze of online capacity.")
flags.DEFINE_integer("max_steps", int(3e4), "Number of training steps.")
flags.DEFINE_integer(
    "start_random_sample", int(1), "Number of training steps to start training."
)
flags.DEFINE_integer( "utd_ratio", int(1), "utd_ratio")

flags.DEFINE_boolean("tqdm", True, "Use tqdm progress bar.")
flags.DEFINE_boolean("save_video", False, "Save videos during evaluation.")
flags.DEFINE_float("offline_ratio", 0.5,"the ratio of offline data")
flags.DEFINE_float("success_ratio", 0.7, "when the success_rate is bigger success_ratio, choose online data")
config_flags.DEFINE_config_file(
    "config",
    #"configs/sac_config.py",
    #"configs/td3_config.py",
    #"configs/iql_airdocking.py",
    #"configs/Align_iql_airdocking.py",
    "configs/MSiql_config.py",
    #"configs/bc_config.py",
    
    #"configs/pixel_bc_config.py",
    "File path to the training hyperparameter configuration.",
    lock_config=False,
)

def mergeOnlineOffline( batch1, batch2):
    merge = lambda d1, d2: {k: np.concatenate((d1[k], d2[k])) for k in d1.keys()}
    merged_dict = merge(batch1, batch2)  
    return merged_dict

# 对batch_size的大小做分割，offline与online做均衡
def getTrainBatch(offlin_data, online_data, batch_size, alpha_t):
    # 对batch_size的大小做分割
    #alpha_t = 0.5 #compute_distribution_ratio()
    #pdb.set_trace()
    n_offline = int(alpha_t * batch_size)
    n_online = batch_size - n_offline
    
    online_batch = online_data.sample(n_online)
    offline_batch = offlin_data.sample_jax(n_offline)
    batch = offline_batch
    #batch = mergeDataset(online_batch, offline_batch)
    return online_batch, offline_batch
    
    
    # agent, info = agent.critic_update(batch)
    # compute_distribution_ratio()  # 计算比例

# Normlize batch_size mix offline ,online
# 这里主要是归一化了所有的return值
def normTrainBatch(dataset):
    return dataset.normalize_returns()

def calculate_average_reward(episode_rewards):
    """计算一段时间内的平均奖励。"""
    return sum(episode_rewards) / len(episode_rewards)

    # 在训练循环中调用
    episode_rewards = [...]  # 保存当前回合的奖励
    performance_metric = calculate_average_reward(episode_rewards)

#pre = "/mnt/workspace_fyt/trans_iql/offline_learn/AlignIQL/Airdocking/train/states/2026"  # 已有的模型加载后的训练
#model_path = pre + "/0317/0317_0316_30k_data23+24___ofr05sr05Env8Att2010Noise05/AirDocking-v8/42/28000/"

"""
模型从头开始训练
"""
model_path = None



"""
专家数据集
"""

expert_path = reply16 + reply21 + reply22 + reply23 + reply24 # 包含有未成功的数据，考虑只是为了完成稳定飞行。
os.environ["WANDB_MODE"] = "online"

def main(_):
    sense_noise = 'self_define_hard_05'
    
    # 获取当前.py文件的路径 
    current_file_path = os.path.abspath(__file__) 
    # 目标路径 (替换为你想复制到的路径) 
    
    tmp_path = os.path.join(FLAGS.save_dir, FLAGS.env_name)
    os.makedirs(tmp_path, exist_ok=True)
    destination_path = tmp_path + '/train_ours_backup.py' 
    # 复制文件 
    shutil.copy(current_file_path, destination_path) 
    print(f"文件已复制到: {destination_path}")
    print(f"环境使用: {FLAGS.env_name}")
    print(f"数据使用：{expert_path}")
    print(f"噪声使用：{sense_noise}")
    
    gym.envs.register(
            id=FLAGS.env_name, #AirDocking-v0
            entry_point='env_air_sb3.'+ Airdocking_version[FLAGS.env_name]+':AMP',  # 指向您的环境类
            )
    wandb.init(project=FLAGS.project_name, name=FLAGS.save_dir.split("/")[-1])
    wandb.config.update(FLAGS)

    env = gym.make(FLAGS.env_name,
                   rew_coeff=rew_coeff_sou, 
                   sense_noise=sense_noise,
                   control_name = "forceThrustOmega",
                   max_step = 5000,
                   dt=0.02)
    env = wrap_gym_episode(env)
    env.seed(FLAGS.seed)

    #这里还支持训练与测试使用不同的环境
    # eval_env = gym.make(FLAGS.env_name)
    # eval_env = wrap_gym_episode(eval_env)
    #eval_env.seed(FLAGS.seed + 42)
    #pdb.set_trace()
    kwargs = dict(FLAGS.config)
    model_cls = kwargs.pop("model_cls")
    agent = globals()[model_cls].create(
        FLAGS.seed, env.observation_space, env.action_space, **kwargs
    )
    #这里其实是加载了原来的模型的。
    if model_path :
        agent = agent.load(model_path)
    #pdb.set_trace()
    """
    offline data
    """
    if len(expert_path) > 10 : 
        ds = D4RLDataset(env, env_type="norm", expert_path=expert_path)

    elif len(expert_path) > 0 :
        datasets = []
        for expert in expert_path:
            data = D4RLDataset(env, env_type="norm", expert_path=expert)
            datasets.append(data)
        ds = reduce(mergeDataset, datasets)
    else: #直接在线获取
        ds = None
    
    """
    online data
    replay_buffer用来加载online 数据
    """
    replay_buffer = ReplayBuffer(
        env.observation_space, env.action_space, FLAGS.online_capacity
    )
    replay_buffer.seed(FLAGS.seed)

    observation, done = env.reset(), False
    success_rate = 0. # 这里是初始化为0，后续会不断更新该值，主要是跟success_ratio进行比较确认是否需要在线
    online_flag = False
    for i in tqdm.tqdm(
        range(1, FLAGS.max_steps + 1), smoothing=0.1, disable=not FLAGS.tqdm
    ):
        # 需要设计一个离在线转换器，什么时候去拿数据，什么时候来训练
        if success_rate >= FLAGS.success_ratio:
            #这个时候拿的才是在线数据
            #pdb.set_trace()
            observation, done = env.reset(), False
            while not done:
                action, _ = agent.eval_actions(observation)
                next_observation, reward, done, info = env.step(action)

                if not done or "TimeLimit.truncated" in info:
                    mask = 1.0
                else:
                    mask = 0.0

                replay_buffer.insert(
                    dict(
                        observations=observation,
                        actions=action,
                        rewards=reward,
                        masks=mask,
                        dones=done,
                        next_observations=next_observation,
                    )
                )
                observation = next_observation
        else:
            offline_batch = ds.sample_jax(FLAGS.batch_size)
            # SACLearner, TD3Learner, ALIGNIQLLearner, IQLLearner
            if ("SAC" in model_cls) or ("TD3" in model_cls):
                #pdb.set_trace()
                agent, update_info = agent.update(offline_batch, FLAGS.utd_ratio)
            elif "MIQL" in model_cls :
                agent, update_info = agent.update(offline_batch, None) # 可能需要加入一个专家做指导
            else:
                agent, update_info = agent.update(offline_batch)
        
        """
        online与offline的数据进行融合，想使用下面的融合要求，FLAGS.offline_ratio！=1，因为需要对online有数据
        """
        if replay_buffer._size > FLAGS.batch_size:
            # the mix of offline_data & online_data 
            online_batch, offline_batch = getTrainBatch(ds, replay_buffer, FLAGS.batch_size, FLAGS.offline_ratio)
            #pdb.set_trace()
            merge_batch = mergeOnlineOffline(online_batch, offline_batch)
            agent, update_info = agent.update(merge_batch)
            if FLAGS.eval_interval > 200:
                FLAGS.eval_interval = FLAGS.eval_interval/2

            if i % FLAGS.log_interval == 0:
                for k, v in update_info.items():
                    wandb.log({f"training/{k}": v}, step=i)
        if i % FLAGS.eval_interval == 0:
            save_path = os.path.join(FLAGS.save_dir, FLAGS.env_name, str(FLAGS.seed))+"/" +str(i)
            os.makedirs(save_path, exist_ok=True)
            #pdb.set_trace()
            eval_info, success_rate = evaluate_for_norm_env(
                agent,
                #eval_env,
                env,
                num_episodes=FLAGS.eval_episodes,
                #save_video=FLAGS.save_video,
            )
            eval_info["success_rate"] = success_rate
            for k, v in eval_info.items():
                wandb.log({f"evaluation/{k}": v}, step=i)
            #pdb.set_trace()    
            agent.save(save_path + "/")


if __name__ == "__main__":
    app.run(main)

import os
pid = os.getpid()
print(f"当前进程的pid为 {pid}")
import sys
# sys.path.append("../env/")
# sys.path.append("../../")

# 获取当前文件所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))

# 添加相对路径（假设要引入项目上两级目录的模块）
sys.path.append(os.path.join(current_dir, "../../"))
sys.path.append("../raisim_airdocking/") #这里导入环境位置


import pdb
from datetime import datetime
from typing import Tuple

from Airdocking.miql.Airdocking_env import *
#from Airdocking.train.states.expert_dataset import *
from Airdocking.test.test_params import *
from Airdocking.test.action_deal import *
from Airdocking.collect_data.CreateDataSet import *

import gym
import numpy as np
import tqdm
from absl import app, flags
from ml_collections import config_flags
from tensorboardX import SummaryWriter

# import wrappers
from jaxrl5.agents import BCLearner, IQLLearner, DDPMIQLLearner, ALIGNIQLLearner, SACLearner, PixelBCLearner,MIQLLearner
from jaxrl5.wrappers import wrap_gym, wrap_gym_episode


from env_air_sb3.env_params import rew_coeff_sou #原始的环境位置
FLAGS = flags.FLAGS

flags.DEFINE_string('env_name', 'AirDocking-v8', 'Environment name.')
flags.DEFINE_string('save_dir', './airdocking_test/', 'wandb logging dir.')
flags.DEFINE_string('model_type', 'miql',"policy name")
flags.DEFINE_integer('seed', 42, 'Random seed.')
flags.DEFINE_integer('eval_episodes', 100,
                     'Number of episodes used for evaluation.')
flags.DEFINE_integer('log_interval', 2000, 'Logging interval.')
flags.DEFINE_integer('eval_interval', 1000, 'Eval interval.')
flags.DEFINE_integer('batch_size', 1024, 'Mini batch size.')
flags.DEFINE_integer('max_steps', int(1e6), 'Number of training steps.')
flags.DEFINE_boolean('tqdm', True, 'Use tqdm progress bar.')
config_flags.DEFINE_config_file(
    'miql_config',
    '../miql/Miql_config.py', 
    'File path to the training hyperparameter configuration.',
    lock_config=False)



def make_env(env_name: str) -> Tuple[gym.Env]:
    env = gym.make(env_name, 
                   rew_coeff=rew_coeff_sou, 
                   sense_noise= sense_noise,
                   control_name = "forceThrustOmega", #forceThrustOmega   # pidThrustOmega
                   max_step=5000)
    
    env = wrap_gym_episode(env)
    return env

def record_episode(episode_number):
    return 10 <= episode_number <= 20

episode_num = 100
model_name = model_path.split("/")[-5] + "_"+model_path.split("/")[-2] 
ft_noise = "True_UseEstimateForceRT_Comp"

#data_file = "/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/dataForTrain/"+model_name+"_ft_noise_"+ft_noise+"_"+str(episode_num)+"/"

#pdb.set_trace()
#为了加入力估计器与MT重新训练
data_file = "/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/dataForTrain/0316/"+model_name+"__envV8"+str(episode_num)+"/"

success_file = data_file + "success/"

os.makedirs(data_file, exist_ok=True)
os.makedirs(success_file, exist_ok=True)
print(data_file)

def main(_):
    gym.envs.register(
        id=FLAGS.env_name, #AirDocking-v0
        entry_point='env_air_sb3.'+ Airdocking_version[FLAGS.env_name]+':AMP',  # 指向您的环境类
        )
    env = make_env(FLAGS.env_name)
    print(f"env_name is {FLAGS.env_name}")
    #pdb.set_trace()
    steps =[]
    filter = ActionSpikeFilter(dim=8)
    if FLAGS.model_type == "miql":
        kwargs = dict(FLAGS.miql_config)
        # agent = IQLLearner.create(
        #         44200, env.observation_space, env.action_space, **kwargs
        #     )
    
    
    #kwargs = dict(FLAGS.config)
    model_cls = kwargs.pop("model_cls")
    agent = globals()[model_cls].create(44200, env.observation_space, env.action_space, **kwargs)
    
    # agent = Learner(FLAGS.seed,
    #                 env.observation_space.sample()[np.newaxis],
    #                 env.action_space.sample()[np.newaxis],
    #                 max_steps=FLAGS.max_steps,
    #                 **kwargs)
    
    agent = agent.load(model_path)
    print("模型"+model_path+"加载完成")
    # test
    ExpertAirDocking = Dataset()
    SuccessDocking = Dataset()
    episode_num_init = 0
    count = [0, 0]
    while episode_num_init < episode_num:
        cache = Dataset(cache=True)  # 每轮对接数据缓存
        obs, done = env.reset(), False
        for i in range(5000):
            action, _ = agent.eval_actions(obs)
            action = filter.filter(action)
            next_obs, total_reward, done, info = env.step(action)
            mask = 1 - done
            data = {'obs': obs,   # 第一架子机状态+六维接触力+第二架子机状态
                    'action': action,
                    'total_reward': np.array([total_reward]),
                    'next_obs': next_obs,
                    'mask': np.array([mask]), #判断是否成功
                    'estimate_force':np.concatenate((env.env.env.env.env.estimate_force.reshape(1,-1)[0],
                                                    env.env.env.env.env.force_torque))
                    }
            cache.add(data)
            obs = next_obs
            # if env.env.env.success_flag:
            #     steps.append(i)
            # time.sleep(0.03)
            if done:
                steps.append(i)
                break
        if env.env.env.success_flag:
            count[0] += 1
            SuccessDocking.add(cache.buffer)
            episode_num_init += 1
        count[1] += 1
        ExpertAirDocking.add(cache.buffer)
        print(count, steps[-1] if env.env.env.success_flag else None, steps[-1])
    
    ExpertAirDocking.save(data_file)
    SuccessDocking.save(success_file)
    # print(count)
    env.close()    
    
    
if __name__ == '__main__':
    app.run(main)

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

flags.DEFINE_string('env_name', 'AirDocking-v7', 'Environment name.')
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
                   control_name ="forceThrustOmega", #"pidThrustOmega",# "forceThrustOmega", #
                   max_step=5000)
    
    env = wrap_gym_episode(env)
    return env

def record_episode(episode_number):
    return 10 <= episode_number <= 20


def main(_):
    gym.envs.register(
        id=FLAGS.env_name, #AirDocking-v0
        entry_point='env_air_sb3.'+ Airdocking_version[FLAGS.env_name]+':AMP',  # 指向您的环境类
        )
    env = make_env(FLAGS.env_name)
    print(f"env_name is {FLAGS.env_name}")
    #pdb.set_trace()
    
    if FLAGS.model_type == "miql":
        kwargs = dict(FLAGS.miql_config)
        # agent = IQLLearner.create(
        #         44200, env.observation_space, env.action_space, **kwargs
        #     )
    
    
    #kwargs = dict(FLAGS.config)
    #pdb.set_trace()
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
    success_count = 0
    success_step = 0
    for count in range(FLAGS.eval_episodes):
        observation, done = env.reset(), False
        step_count = 0
        print(count)
        while not done:
            step_count += 1
            #pdb.set_trace()
            #action, _ = agent.sample_actions(observation)
            # observation = np.array([0.00000000e+00,  0.00000000e+00,  0.00000000e+00, 
            #                         -1.97235237e-03,2.86038917e-03, -2.63055857e-03, 
            #                         9.99897139e-01,  1.42661013e-02,1.55515912e-03, 
            #                         -1.43435843e-02,  9.96913344e-01,  7.71898613e-02,
            #                         -4.49151519e-04, -7.72042192e-02,  9.97015199e-01, 
            #                         -5.72795980e-04,2.69139558e-03,  2.60147592e-03,
            #                         0.00000000e+00,  0.00000000e+00, 0.00000000e+00,  
            #                         0.00000000e+00,  0.00000000e+00,  0.00000000e+00,
            #                         0.00000000e+00,  0.00000000e+00,  0.00000000e+00, 
            #                         1.61681155e-03,-1.38727055e-03, -8.81088079e-05,  
            #                         9.99072301e-01, -4.01872570e-02,1.54806173e-02, 
            #                         4.04586866e-02,  9.99025578e-01, -1.76385437e-02,
            #                         -1.47566882e-02,  1.82485038e-02,  9.99724578e-01,  
            #                         1.09473709e-03,  6.61924249e-04 , 2.15131231e-03])
            
            action, _ = agent.eval_actions(observation)
            #pdb.set_trace()
            observation, _, done, info = env.step(action)
        if env.success_flag:
            print(step_count)
            success_step += step_count
            success_count += 1
            print(f"成功次数 is {success_count}, 共计{count+1} , 成功率 is {success_count/(count+1)}")   
            print(f"平均成功步长 is {success_step} / {success_count} is : {success_step/success_count}")      
    print("test "+ str(FLAGS.eval_episodes)+" finish!")
    print(model_path)
    print("model "+ model_path.split("/")[-2] + " success rate is " +str(success_count/FLAGS.eval_episodes))
    #print(env.env.env.env.env.sense_noise)
    
    
if __name__ == '__main__':
    app.run(main)

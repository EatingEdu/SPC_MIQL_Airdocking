import os
pid = os.getpid()
print(f"当前进程的pid为 {pid}")
import sys
# sys.path.append("../env/")
# sys.path.append("../../")

# 获取当前文件所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, "../../"))
sys.path.append("../raisim_airdocking/") #这里导入环境位置


import pdb
from datetime import datetime
from typing import Tuple

from Airdocking.miql.Airdocking_env import * 
from Airdocking.test.test_params import *
from Airdocking.test.action_deal import *

import gym
import numpy as np
import tqdm
from absl import app, flags
from ml_collections import config_flags
from Airdocking.test_real.test_airdocking_real import *  
from env_air_sb3.env_params import rew_coeff_sou #原始的环境位置
from jaxrl5.wrappers import wrap_gym, wrap_gym_episode
FLAGS = flags.FLAGS
flags.DEFINE_string('env_name', 'AirDocking-v6', 'Environment name.')


def make_env(env_name: str) -> Tuple[gym.Env]:
    env = gym.make(env_name, 
                   rew_coeff=rew_coeff_sou, 
                   sense_noise= sense_noise,
                   control_name = "forceThrustOmega",
                   max_step=5000)
    
    env = wrap_gym_episode(env)
    return env
 
def main(_):
    gym.envs.register(
        id= FLAGS.env_name, #AirDocking-v0
        entry_point='env_air_sb3.'+ Airdocking_version[FLAGS.env_name]+':AMP',  # 指向您的环境类
        )
    env = make_env(FLAGS.env_name)
    print(f"env_name is {FLAGS.env_name}")
    filter = ActionSpikeFilter(dim=8)
    #npz_path = "../test_real/Miql_estimateF_MT_data4+6+7_envTTF__20750_output_arm_params/actor_arm.npz"
    npz_path = "../test_real/modeldata8+9+10_envTTTrandomM41k__data9+11+12_envTTTrandomM15_offRatio05_sR05__13625_output_arm_params/actor_arm.npz"
    npz_path = "../test_real/data16_of05_sr02__envNoEFD_att15__27625_output_arm_params/actor_arm.npz"
    npz_path = "../test_real/0310_M27625_data18_0f05sr08__att30EnvV7__13125_output_arm_params/actor_arm.npz"
    print(f"npz_parh:",npz_path)
    predictor = ModelPredict(npz_path)
    
    success_count = 0
    success_step = 0
    for count in range(100):
        observation, done = env.reset(), False
        step_count = 0
        print(count)
        while not done:
            step_count += 1
            observation = np.array([ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.18469537e-03,
                                -5.13982826e-03, -2.77400622e-03,  9.99944785e-01,  9.36612807e-03,
                                -4.76465842e-03, -9.01700490e-03,  9.97599432e-01,  6.86590678e-02,
                                5.39629016e-03, -6.86123139e-02,  9.97628804e-01, -2.01887824e-03,
                                -1.57734519e-03, -1.63225026e-03,  0.00000000e+00,  0.00000000e+00,
                                0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  0.00000000e+00,
                                0.00000000e+00,  0.00000000e+00,  0.00000000e+00, -9.74993622e-04,
                                -1.09738077e-03,  2.56247118e-04,  9.98423833e-01, -5.50994626e-02,
                                1.06723886e-02,  5.53614934e-02,  9.98126538e-01, -2.60483905e-02,
                                -9.21714193e-03,  2.65981732e-02,  9.99603712e-01, -1.82813918e-03,
                                -1.93111598e-03, -1.10972906e-06])
            action = predictor.eval_action(observation)
            action = filter.filter(action)
            print(action)
            observation, _, done, info = env.step(action)
        if env.success_flag:
            print(step_count)
            success_step += step_count
            success_count += 1
            print(f"成功次数 is {success_count}, 共计{count+1} , 成功率 is {success_count/(count+1)}")   
            print(f"平均成功步长 is {success_step} / {success_count} is : {success_step/success_count}")      
    print("test "+ str(FLAGS.eval_episodes)+" finish!")
    print(npz_path)
    print("model "+ npz_path.split("/")[-2] + " success rate is " +str(success_count/FLAGS.eval_episodes))
    #print(env.env.env.env.env.sense_noise)
    
    
if __name__ == '__main__':
    app.run(main)
import sys
from tqdm import tqdm
import numpy as np
#from AMP_sample_contact_velRandom_0113_xz05rot1None import AMP
from AMP_sample_contact_velRandom_0305_attRan import AMP
from env_params import rew_coeff_sou
import time
import os
import pdb
pid = os.getpid()
print(f"当前进程的pid为 {pid}")




episode_num = 100
sense_noise = "default" #"default" #"default"#"self_define_hard"

if sense_noise == "default" or sense_noise==None:
    noise_ =  str(sense_noise)
elif sense_noise == "self_define_hard":
    noise_ = "selfDefineHard"
    
estimate_force = "0305"
  
#pid 
#数据存储路径
data_file = "/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/dataForTrain/0305_attRan_env"+str(episode_num)+"/"
success_file = data_file + "success/"


os.makedirs(data_file, exist_ok=True)
os.makedirs(success_file, exist_ok=True)
print(data_file)
# data_file = "/mnt/workspace_fyt/fyt/BIT_raisim_docking/raisim_airdocking/dataset/ExpertAirDocking/sense_noise_default/extension_500_maxStep5000/"
# success_file = "/mnt/workspace_fyt/fyt/BIT_raisim_docking/raisim_airdocking/dataset/ExpertAirDocking/sense_noise_default/extension_500_maxStep5000/success/"

class Dataset:
    def __init__(self, cache=False):
        self.buffer = {'obs': [],
                       'action': [],
                       'total_reward': [],
                       'next_obs': [],
                       'mask': [],}
        self.cache = cache

    def init(self):
        pass

    def add(self, data: dict):
        if self.cache:
            for key in data:
                self.buffer[key].append(data[key])
        else:
            for key in data:
                self.buffer[key].extend(data[key])

    def save(self, datapath=None):
        for key in self.buffer:
            path = datapath + f"{key}"
            np.save(file=path, arr=self.buffer[key])


if __name__ == '__main__':
    count = [0, 0]
    steps = [0]
    #pdb.set_trace()
    env = AMP(rew_coeff=rew_coeff_sou,
              sense_noise=sense_noise,
              max_step = 5000,
              control_name='pidThrustOmega'
              )
    ExpertAirDocking = Dataset()
    SuccessDocking = Dataset()
    episode_num_init = 0
    success_step = 0
    while episode_num_init < episode_num:
        try:
            cache = Dataset(cache=True)  # 每轮对接数据缓存
            obs = env.reset()
            steps_count = 0
            
            # while (np.abs(obs[3:6]) > 0.1).any():
            #     obs = env.reset()
            #     #time.sleep(0.1)
            #     steps_count = 0
            #     success_step = 0
            for i in range(5000):
                #pdb.set_trace()
                # action1 = env.env.policy.stepThrustOmega(dynamics=env.env.dynamics, goal=env.env.goal)
                # action2 = env.env2.policy.stepThrustOmega(dynamics=env.env2.dynamics, goal=env.env2.goal)
                # action = np.concatenate([action1, action2])
                action = env.action_space.sample()
                steps_count += 1
                next_obs, total_reward, done, info = env.step(action)
                mask = 1 - done
                data = {'obs': obs,   # 第一架子机状态+六维接触力+第二架子机状态
                        'action': env.action,
                        'total_reward': np.array([total_reward]),
                        'next_obs': next_obs,
                        'mask': np.array([mask]), #判断是否成功
                        }
                cache.add(data)
                obs = next_obs
                # if env.success_flag:
                #     steps.append(i)
                # time.sleep(0.03)
                if done:
                    steps.append(i)
                    break
            if env.success_flag:
                success_step += steps_count
                count[0] += 1
                SuccessDocking.add(cache.buffer)
                episode_num_init += 1
            count[1] += 1
            ExpertAirDocking.add(cache.buffer)
            #pdb.set_trace()
            print(count, steps[-1] if env.success_flag else None, steps[-1])
            print(f"平均成功步长 is {success_step} / {count[0]+1} is : {success_step/(count[0]+1)}")
        except:
            data_file_path = data_file
            success_file_path = success_file
            ExpertAirDocking.save(data_file_path)
            SuccessDocking.save(success_file_path)
            print("except save in "+data_file)
            env.close()

    data_file_path = data_file
    success_file_path = success_file
    
    ExpertAirDocking.save(data_file_path)
    SuccessDocking.save(success_file_path)
    # print(count)
    env.close()

    # test
    # load_expert_dataset = {}
    #
    # for key in ExpertAirDocking.buffer:
    #     load_data_file_path = os.path.join(data_file_path, key + '.npy')
    #
    #     load_expert_dataset[key] = np.load(load_data_file_path)
    #
    # a = 1
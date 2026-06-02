import sys
import os
sys.path.append("..")
import numpy as np
import gym
from gym import spaces
from env_air_sb3.Base import *
from collections import Counter
from controller.quad_utils import *
#from memory_profiler import profile
import gc as gc_collect


# try:
#     from garage.core import Serializable
# except:
#     print("WARNING: garage.core.Serializable is not found. Substituting with a dummy class")
#     class Serializable:
#         def __init__(self):
#             pass
#         def quick_init(self, locals_in):
#             pass

class AMP(gym.Env):

    """
    file_1:     : load the first urdf model
    file_2      : load the second urdf model
    reward_type : choose different reward
    rew_coeff   : reward super parameters
    train_type  : only train some one or two
    """
    metadata = {'render.modes': ['human']}
    #pdb.set_trace()
    def __init__(self,file_1=os.path.dirname(__file__)+"/../rsc/AirDocking_6/airDocking.urdf",
                file_2 = os.path.dirname(__file__)+"/../rsc/AirDocking_6/airDocking.urdf" ,
                reward_type = "sou",
                rew_coeff = dict(),
                train_type = "double" ,
                sense_noise = None,
                control_name = "pidThrustOmega",
                max_step = 5000,
                AquaML=False,
                dt = 0.01,
                change_goal_flag = True) -> None:
        
        self.AquaML = AquaML

        self.success_flag = False

        self.room_box = room_box
        self.obs_repr = obs_repr
        self.train_type = train_type
        self.control_name = control_name
        # pdb.set_trace()
        # file_path = os.getcwd()
        self.env = quadrotorEnv(file_1, name="F450", 
                                control_name=control_name, 
                                desired_force=desired_force,
                                reward_type=reward_type,
                                rew_coeff = rew_coeff,
                                sense_noise = sense_noise,
                                max_step = max_step,
                                dt = dt,
                                ft_noise = ft_noise,
                                uav_id = "uav1")
        self.env2 = quadrotorEnv(file_2, name="F450_2", 
                                first=False, world = self.env.world,
                                control_name=control_name,
                                desired_force=-desired_force,
                                reward_type=reward_type,
                                rew_coeff = rew_coeff,
                                sense_noise = sense_noise,
                                max_step = max_step,
                                dt=dt,
                                ft_noise = ft_noise,
                                uav_id = "uav2")
        self.env2.goal = goal2 
        self.env.quadrotor.setGeneralizedCoordinate(gc)
        self.env2.quadrotor.setGeneralizedCoordinate(gc2)
        self.rew_coeff = rew_coeff_sou
        self.reset()
        self.max_step = max_step
        self.action = np.zeros(8)
        self.action_prev = copy.deepcopy(self.action)
        
        self.rew_coeff.update(rew_coeff)
        # #pattern
        # self.change_goal_flag = change_goal_flag
        # self.dis_judge = 0
        #self.vel_ = 0
        self.last_dis_flag = False
        self.dt = dt
        # 
        self.tau1_xyz_world = np.zeros(3)
        self.tau2_xyz_world = np.zeros(3)
        
    def step(self, action=np.zeros(8)):
        #pdb.set_trace()
        self.action = action
        #print(self.env.step_count)
        #pdb.set_trace()
        if self.action_space.shape[0] == 8:
            env_action = action[:4]
            env2_action = action[4:]
        elif self.action_space.shape[0] == 36:
            env_action = action[:18]
            env2_action = action[18:]
        elif self.action_space.shape[0] == 6:
            env_action = action[:3]
            env2_action = action[3:]
        elif self.action_space.shape[0] == 3:
            env_action = self.env.goal
            env2_action = action
        # elif self.control_name == "velocityYaw":
        #     env_action = np.
        #     env2_action = action[:4]

        #self.getDesforce()
        #pdb.set_trace()
        #判定goal2是否还需要发生改变
        #self.change_goal()
        if self.train_type == "double":
            observation, reward1, done1, info1 = self.env.step(env_action)
            observation2, reward2, done2, info2 = self.env2.step(env2_action)
            self.env.world.integrate()
            
            critic_obs1 = self.env.get_critic_obs()
            critic_obs2 = self.env2.get_critic_obs()
            if done1 or done2:
                done = True
            else:
                done = False    
            #reward, info = self.getReward()
            if self.control_name == "velocityYaw":
                reward, info = self.getRewardRatio()
            else:
                reward, info = self.contactRatio()
            done = False
            # reward = reward1 + reward2
            # info = {key: info1.get(key, 0) + info2.get(key, 0) for key in set(info1) | set(info2)}
        elif self.train_type == "singleA":
            observation, reward, done, info = self.env.step(env_action)
            observation2, reward2, done2, info2 = self.env2.step(env2_action)
            
            critic_obs1 = self.env.get_critic_obs()
            critic_obs2 = self.env2.get_critic_obs()
            
            # critic_obs1 = np.concatenate([self.env.pos,])
            self.env.world.integrate()
        elif self.train_type == "singleB":
            observation2, reward, done, info = self.env2.step(env2_action)
            observation, reward2, done2, info2 = self.env.step(env_action)
            
            critic_obs1 = self.env.get_critic_obs()
            critic_obs2 = self.env2.get_critic_obs()
            self.env.world.integrate()
        #info = dict(Counter(info1) + Counter(info2)) #info1 + info2
        if self.control_name == "pidThrustOmega" and not done:
            if self.change_goal():
                done = self.find_pattern_done()
                self.success_flag = done

        elif self.control_name == "forceThrustOmega" and not done:
            if self.change_goal():
                done = self.find_pattern_done()
                self.success_flag = done
        else:
            done = (self.env.step_count > self.max_step)
        # if not done :
        #     done = self.find_pattern_done() or (self.env.step_count > self.max_step)
            # and self.env.step_count > self.max_step:
            # done = True
        # if self.control_name == "thrustOmega":
        #     self.change_goal_twice()
        #done = False
        #self.dis_judge = 0
        if self.env.crashed or self.env2.crashed or self.env.step_count > self.max_step:# or done1 or done2:
            done = True
          
        if self.control_name == "pidThrustOmega":
            self.action = np.concatenate([self.env.action, self.env2.action])
            
        amp_obs1 = deepcopy(observation)
        amp_obs2 = deepcopy(observation2)
        
        amp_obs1[:3] = amp_obs1[:3] + self.env.goal - self.goal1
        amp_obs2[:3] = amp_obs2[:3] + self.env2.goal - self.goal2
            
        #amp_obs1[19] = 1.0
        obs = np.concatenate([amp_obs1,amp_obs2[:18]])
        
        critic_obs = np.concatenate([
            critic_obs1,
            critic_obs2[:18]
        ])
        
        #done = False
        self.action_prev = copy.deepcopy(self.action)
        if self.AquaML:
            return obs, critic_obs, reward, done, {'rewards': info}
        else:
            return obs, reward, done, {'rewards': info}
            
        
        
    
    def get_observation_and_action_space(self,):
        if self.obs_repr == "xyz_vxyz_rot_omega_force_torque_xyz_vxyz_rot_omega":
            ## Creating observation space
            # pos, vel, rot, rot vel
            self.obs_comp_sizes = [3, 3, 9, 3, 3, 3 ,3, 3, 9, 3]
            self.obs_comp_names = ["xyz", "Vxyz", "R", "Omega", "force", "torque", "xyz2", "Vxyz2", "R2", "Omega2"]
            obs_dim = np.sum(self.obs_comp_sizes)
            obs_high =  np.ones(obs_dim)
            obs_low  = -np.ones(obs_dim)
            
            # xyz room constraints
            obs_high[0:3] = self.room_box[1] - self.room_box[0] #i.e. full room size
            obs_low[0:3]  = -obs_high[0:3]

            obs_high[24:27] = self.room_box[1] - self.room_box[0] #i.e. full room size
            obs_low[24:27]  = -obs_high[24:27]

            # Vxyz
            obs_high[3:6] = self.env.dynamics.vxyz_max * obs_high[3:6]
            obs_low[3:6]  = self.env.dynamics.vxyz_max * obs_low[3:6] 

            obs_high[27:30] = self.env.dynamics.vxyz_max * obs_high[27:30]
            obs_low[27:30]  = self.env.dynamics.vxyz_max * obs_low[27:30] 

            # Omega
            obs_high[15:18] = self.env.dynamics.omega_max * obs_high[15:18]
            obs_low[15:18]  = self.env.dynamics.omega_max * obs_low[15:18] 

            obs_high[39:42] = self.env.dynamics.omega_max * obs_high[39:42]
            obs_low[39:42]  = self.env.dynamics.omega_max * obs_low[39:42] 

        self.observation_space = spaces.Box(obs_low, obs_high, dtype=np.float32)
        #pdb.set_trace()
        if self.control_name == "thrustOmegaPolicy36":
            self.action_space = spaces.Box(np.concatenate([obs_low[:18],obs_low[-18:]]), np.concatenate([obs_high[:18],obs_high[-18:]]), dtype=np.float32)
        elif self.control_name == "thrustOmegaPolicy6":
            self.action_space = spaces.Box(np.concatenate([obs_low[:3],obs_low[:3]]), np.concatenate([obs_high[:3],obs_high[:3]]), dtype=np.float32)
        elif self.control_name == "thrustOmegaPolicy3":
            self.action_space = spaces.Box(obs_low[:3], obs_high[:3],dtype=np.float32)
        elif self.control_name == "velocityYaw":
            #pdb.set_trace()
            self.action_space = spaces.Box(np.concatenate([obs_low[3:6], [obs_low[17]]]), np.concatenate([obs_high[3:6], [obs_high[17]]]), dtype=np.float32)
        else:
            self.action_space = None
        return self.observation_space, self.action_space

    def get_action_space(self,):
        circle_per_sec = 2 * np.pi
        max_rp =  circle_per_sec
        max_yaw = circle_per_sec
        min_g = -1.0
        max_g = self.env.dynamics.thrust_to_weight - 1.0
        self.low  = np.array([min_g, -max_rp, -max_rp, -max_yaw, min_g, -max_rp, -max_rp, -max_yaw])
        self.high = np.array([max_g,  max_rp,  max_rp,  max_yaw, max_g, max_rp,  max_rp,  max_yaw])
        return spaces.Box(self.low, self.high, dtype=np.float32)

    #改变目标位置的判定
    def change_goal(self,):
        
        if self.env.step_count > 100 and not np.any(self.env.dynamics.contact_force) and self.change_goal_flag:
            #pdb.set_trace()
            self.vel_ += 0.000001
            #self.vel_ += 100.1
            self.env2.goal[1] += self.vel_ * self.env.dt  #运动到位的成功率
        if ((np.abs(self.env2.dynamics.pos[2] - self.env.dynamics.pos[2])>0.03) \
            and np.any(self.env.dynamics.contact_force > 0.1) \
            and np.abs(self.env2.goal[1] - self.env.goal[1]) < 1.2 
            and self.control_name == "pidThrustOmega") :#\  
            #or ( self.env.step_count > 3000):#and self.change_goal_flag:
            #pdb.set_trace()
            #print("卡住")
            self.vel_ = -0.03
            self.env2.goal[1] += self.vel_ * self.env.dt
            #print(f"self.env2.goal is {self.env2.goal[1]} ")
            self.vel_ = 0.3
            return False
            
        if np.abs(self.env2.goal[1] - self.env.goal[1]) <= 0.54:
            self.change_goal_flag = False  
        else:
            self.change_goal_flag = True  
        return True

    #改变目标位置的判定
    def change_goal_twice(self,):
        if np.linalg.norm(self.env2.dynamics.pos[1] - self.env2.goal[1]) <= 0.1:
            if np.abs(self.env.goal[1] - self.env2.goal[1]) == 1.:
                self.env2.goal[1] -= 0.24
            elif np.abs(self.env.goal[1] - self.env2.goal[1]) == 1.-0.24:
                self.env2.goal[1] -= 0.36

    #对接成功的判定
    def find_pattern_done(self,):
        
        if self.dis_judge >200:
            #pdb.set_trace()
            print("-------------1完全对接--------------------")
            return True
        else:
            return False

    def getLossYXZ(self, position1, position2):
        loss_y = self.rew_coeff["goal_y"] * np.linalg.norm(position1[1] - position2[1] - 0.54)
        
        x_z_env1 = np.array([position1[0], position1[2]])
        x_z_env2 = np.array([position2[0], position2[2]])
        
        dis_xz = np.linalg.norm(x_z_env1-x_z_env2)
        
        loss_xz = self.rew_coeff["goal_xz"]*dis_xz
        
        return loss_y, loss_xz, dis_xz

    def getRewardRatio(self,):
        reward , info = self.contactRatio()
        force_rew = -self.rew_coeff["force"] * np.linalg.norm(self.env.dynamics.contact_force - self.env.dynamics.desired_force_world)
        
        
        action_rew = -self.rew_coeff["action_change"] * np.linalg.norm(self.action_prev - self.action)

        reward = np.sum([reward,
                        force_rew,
                        action_rew])

        info["force_rew"] = force_rew
        info["action_rew"] = action_rew

        return reward, info

    def contactRatio(self,):
        #无人机当前位置转机体位置描述：
        # body_position1 = self.env.dynamics.rot @ self.env.dynamics.position 
        # body_position2 = self.env2.dynamics.rot @ self.env2.dynamics.position 
        
        # 1 飞机是桶，2 飞机是尖头
        # 强制2号飞机在1号飞机右边
        
        # TODO:矫正物理参数
        # pdb.set_trace()
        tau1_xyz = np.array([0,-0.45,-0.03])
        tau2_xyz = np.array([0,0.39,-0.03])
        
        depth_tau = self.rew_coeff["depth_tau"] # 套筒深度
        
        diameter = 0.10 #套筒直径
        
        # 套筒goal位置与 套尖goal位置
        goal1 = self.env.dynamics.pos +  tau1_xyz
        goal2 = self.env.dynamics.pos + np.array([0,-0.31,-0.03])
        
        
        # reward设置
        maximun_overlap_reward = self.rew_coeff["maximun_overlap_reward"]
        minimun_overlap_reward = self.rew_coeff["minimun_overlap_reward"]
        minimun_joint_depth = self.rew_coeff["minimun_joint_depth"] # 最小接触深度 p2-p1, 启动接触奖励最小值 
        
        
        # coeficient
        overlap_coeff = self.rew_coeff["overlap_coeff"]
        position_coeff = self.rew_coeff["position_coeff"]
        orientation_coeff = self.rew_coeff["orientation_coeff"]
        
        
        
        ##############################
        # 获取套筒端位置, 位置姿态位置
        ##############################
        
        # 获取两个无人机位置
        position1 = self.env.dynamics.pos
        position2 = self.env2.dynamics.pos
        
        position_xz = np.linalg.norm(np.linalg.norm(position1[0]-position2[0]) + np.linalg.norm(position1[2]-position2[2]))
        position_xyz = np.linalg.norm(np.linalg.norm(position1-position2))
        position_z = np.linalg.norm(np.linalg.norm(position1[2] - position2[2]))
        # print(f"position_xz is {position_xz}")
        # print(f"position_xyz is {position_xyz}")
        # print(f"position_z is {position_z}")
        # 获取套筒在世界坐标系下的表示
        tau1_xyz_world = position1 + self.env.dynamics.rot @ tau1_xyz
        tau2_xyz_world = position2 + self.env2.dynamics.rot @ tau2_xyz
        self.tau1_xyz_world = tau1_xyz_world
        self.tau2_xyz_world = tau2_xyz_world
        # a1 = self.env.dynamics.rot @ tau1_xyz
        
        # a1 = a1 / np.linalg.norm(a1)
        
        # a2 = self.env2.dynamics.rot @ tau2_xyz
        
        # a2 = a2 / np.linalg.norm(a2)        
        # print('tau1_xyz_world', a1)
        # print('tau2_xyz_world', a2)
        
        # 套筒和套尖端loss ，这是由于姿态导致的套筒与套尖的位置误差
        loss_pos1 = np.linalg.norm(goal1 - tau1_xyz_world)  
        loss_pos2 = np.linalg.norm(goal2 - tau2_xyz_world)
        
        #桶尖位置差
        loss_tong_jian = np.abs(np.linalg.norm(tau1_xyz_world - tau2_xyz_world) - 0.14)
        #print(f"桶尖差 {loss_tong_jian}")
        # 子机姿态loss
        rot_cos1 = ((self.env.dynamics.rot[0, 0] + self.env.dynamics.rot[1, 1] + self.env.dynamics.rot[
            2, 2]) - 1.) / 2.
        rot_cos2 = ((self.env2.dynamics.rot[0, 0] + self.env2.dynamics.rot[1, 1] + self.env2.dynamics.rot[
            2, 2]) - 1.) / 2.
        
        loss_rotaion1 = np.arccos(np.clip(rot_cos1, -1., 1.))
        loss_rotaion2 = np.arccos(np.clip(rot_cos2, -1., 1.))
        
        loss_pos = - np.exp(-loss_pos1 - loss_pos2) * position_coeff
        loss_rotaion = (loss_rotaion1 + loss_rotaion2) * orientation_coeff
        
        ##############################
        # 判断是否接触，给予趋势奖励
        ##############################
        
        # 接触最大奖励距离
        maximun_overlap_reward_dis = minimun_joint_depth + depth_tau
        
        # 2号无人机尖头位置到1号无人机套筒右端圆心位置的距离(x,z)
        p1_xz = np.array([tau1_xyz_world[0], tau1_xyz_world[2]])
        p2_xz = np.array([tau2_xyz_world[0], tau2_xyz_world[2]])
        
        p1_y = tau1_xyz_world[1]
        p2_y = tau2_xyz_world[1]
        
        dis_xz = np.linalg.norm(p1_xz-p2_xz)
        
        # TODO: reward提升，但是位置下降原因：不是绝对位置上的对接而是相对位置上的对接
        action_rew = -self.rew_coeff["action_change"] * np.linalg.norm(self.action_prev - self.action)

        #action_loss = np.exp(action-action_prev)
        
        
        
        if not self.env.crashed or self.env2.crashed:
            if dis_xz <= diameter/2.0 and p2_y - p1_y <= depth_tau + 0.025:
            # print(f"p1_y-p2_y is : {p1_y-p2_y}")
                if p1_y - p2_y <= minimun_joint_depth:
                
                    overlapping_reward = minimun_overlap_reward - (p1_y - p2_y - minimun_joint_depth) * (maximun_overlap_reward - minimun_overlap_reward) / (maximun_overlap_reward_dis)
                    overlapping_reward = overlapping_reward * overlap_coeff 
                    #pdb.set_trace()
                    angle = rotationMatrixToEulerAngles(self.env.rot_b)*(180/np.pi)
                    angle2 = rotationMatrixToEulerAngles(self.env2.rot_b)*(180/np.pi)
                    # print(np.abs(np.linalg.norm(angle)))
                    # if loss_tong_jian < 0.001 and p2_y - p1_y >= depth_tau-0.025 and position_z < 0.04 and position_xz < 0.02 and \
                    #     (np.abs(np.linalg.norm(angle))<1 and np.abs(np.linalg.norm(angle2)) < 1 ): #and self.dis_judge > 300:
                    #print(f" p2_y - p1_y is {p2_y - p1_y}")  # 0.125 
                    if  p2_y - p1_y >= depth_tau - 0.028 and p2_y - p1_y < 0.16 :#and loss_pos1 < 0.02 and loss_pos2< 0.02:# and (np.abs(np.linalg.norm(angle))<3 and np.abs(np.linalg.norm(angle2)) < 3 ):#  and position_z < 0.01 and position_xz < 0.02 :
                        #pdb.set_trace()
                        # cumulate jis_judge
                        self.dis_judge += 1 
                        #print(self.dis_judge)
                        # if self.dis_judge > 200c
                        # :
                        #     # print("完全对接")
                        #     force = self.env.dynamics.contact_force - self.env.dynamics.desired_force_world
                        #     print(f"force is {self.env.dynamics.contact_force[1]}")
                        
                        #print()
                        #print("接触成功")
                    # else:
                    #     self.dis_judge = 0
                    #print(self.dis_judge)
                else:
                    overlapping_reward = 0
            else:
                overlapping_reward = 0
        else:
            overlapping_reward = 0
        
        # if dis_xz <= diameter/2.0:
        #     # print(f"p1_y-p2_y is : {p1_y-p2_y}")
        #     if p1_y - p2_y <= minimun_joint_depth:
                
        #         overlapping_reward = minimun_overlap_reward - (p1_y - p2_y - minimun_joint_depth) * (maximun_overlap_reward - minimun_overlap_reward) / (maximun_overlap_reward_dis)
        #         overlapping_reward = overlapping_reward * overlap_coeff
        #         #pdb.set_trace()
        #         if p2_y - p1_y >= depth_tau-0.025:
                    
        #             print("接触成功")
        #     else:
        #         overlapping_reward = 0
        # else:
        #     overlapping_reward = 0
            
        
        reward = -np.sum([
            loss_pos,
            loss_rotaion,
            -overlapping_reward
        ])
        
        # print(reward)
        rew_info = {
            "rew_main":reward,
            "loss_pos1": loss_pos1,
            "loss_pos2": loss_pos2,
            "loss_pos": loss_pos,
            "loss_rotaion1": loss_rotaion1,
            "loss_rotaion2": loss_rotaion2,
            "loss_rotaion": loss_rotaion,
            "overlapping_reward": overlapping_reward,
        }
        

        return reward, rew_info
        
    def setGoal2(self,):
        tau1_xyz = np.array([0,-0.45,-0.03])
        tau2_xyz = np.array([0,0.39,-0.03])
        
        depth_tau = self.rew_coeff["depth_tau"] # 套筒深度
        
        diameter = 0.10 #套筒直径
        
        # 套筒goal位置
        goal1 = self.env.goal +  tau1_xyz
        goal2 = self.env.goal + np.array([0,-0.31,-0.03])
        uav_goal2 = goal2 - np.array([0, 0.39, -0.03])

        return uav_goal2

    def set_init_random_goal(self,):
        tmp_xy = np.random.randint(-10, 9, (2))
        tmp_z = np.random.randint(6,8,(1))
        tmp = np.insert(tmp_xy, 2, values = tmp_z, axis=0)
        point = np.random.rand(3) #多goal （0，0，2）(3，4，2)（6，0，2）
        goal = tmp + point
        pos = np.random.uniform(-2, 2, size=(3,)) + goal
        pos = np.clip(pos, a_min=room_box[0], a_max=room_box[1])
        return goal, pos
    
    def set_init_fixed_goal(self,):
        goal = np.array([0.,0.,3.])
        pos = np.random.uniform(-1., 3.0, size=(3,)) + goal
        return goal, pos

    def random_allVel(self, vel_limit, angleVel_limit):
        vel = np.random.uniform(-vel_limit, vel_limit, size=(3,))
        angle_vel = np.random.uniform(-angleVel_limit, angleVel_limit, size=(3,))
        vel[1] = np.abs([vel[1]])
        return vel,  angle_vel
    
    def reset(self,):
        #pdb.set_trace()
        #random goal and pos
        
        # goal, pos = self.set_init_random_goal()
        goal, pos = self.set_init_fixed_goal()
        
        # TODO: 使用fixed goal
        pos = goal
        gc[:3] = pos
        
        goal2 = copy.deepcopy(goal)
        goal2[1] -= 1.0# 2.0
        pos2 = copy.deepcopy(pos)
        pos2[1] -=  3.0# 3.0
        gc2[:3] = pos2
        
        pos2 = np.zeros(3)

        goal2 = self.setGoal2() 
        goal2[1] = -2.0
        
        pos2[1] = goal2[1] + random.uniform(-3., 1.)
        pos2[0] = goal2[0] + random.uniform(-3., 3.)
        pos2[2] = goal2[2] + random.uniform(-3., 3.)

        # pos2[1] = goal2[1] - 0.15
        # pos2[0] = goal2[0]
        # pos2[2] = goal2[2]

        # pos2[1] = goal2[1] + -1            #left
        # pos2[0] = goal2[0] + 0.3             #back
        # pos2[2] = goal2[2] + 0.1           #up
        
        
        gc2[:3] = pos2

        self.env.goal = goal
        self.env2.goal = goal2
        
        self.goal1 = deepcopy(goal)
        self.goal2 = deepcopy(goal2)
        
        self.env.quadrotor.setGeneralizedCoordinate(gc)
        self.env2.quadrotor.setGeneralizedCoordinate(gc2)

        if self.control_name == "thrustOmegaPolicy3":
            #random_att
            rot1 = randomRot(0, np.pi/30)
            self.env.quadrotor.setBaseOrientation(rot1)

            # rot2 = randomRot(0, np.pi/20)
            # self.env.quadrotor.setBaseOrientation(rot2)
        else:
            #random_att
            # rot1 = randomRot(0., 0.)
            # self.env.quadrotor.setBaseOrientation(rot1)
            #pdb.set_trace()
            angle = np.pi/30
            #angle = np.pi/50 
            rot = randomRot(angle, np.pi/20)
            self.env.quadrotor.setBaseOrientation(rot)
            
            angle = np.pi/30
            #angle = np.pi/50 
            rot2 = randomRot(angle, np.pi/20)
            self.env2.quadrotor.setBaseOrientation(rot2)
            
            prop_vel = 20
            vel_limit = 0.1
            angleVel_limit = 0.2
            #pdb.set_trace()
            random_vel1, random_angleVel1 = self.random_allVel(vel_limit, angleVel_limit)
            gv1 = np.concatenate([random_vel1, random_angleVel1, [prop_vel, prop_vel,prop_vel,prop_vel]])
            self.env.quadrotor.setGeneralizedVelocity(gv1)
            
            random_vel2, random_angleVel2 = self.random_allVel(vel_limit, angleVel_limit)
            gv2 = np.concatenate([random_vel2, random_angleVel2, [prop_vel, prop_vel,prop_vel,prop_vel]])
            self.env2.quadrotor.setGeneralizedVelocity(gv2)
        
        #pdb.set_trace()
        self.env.world.integrate()
        observation = self.env.reset()
        observation2 = self.env2.reset()
        self.env2.force_contact_seg = self.env.force_contact_seg
        # print(observation[3:6])
        # print(observation[15:18])
        # while (np.abs(observation[3:6]) > 0.1).any() or (np.abs(observation2[3:6]) > 0.1).any() or \
        #  (np.abs(observation[15:18]) > 0.1).any() or (np.abs(observation2[15:18]) > 0.1).any():
        #         self.env.world.integrate()
        #         observation = self.env.reset()
        #         observation2 = self.env2.reset()
        
        #完全对接的判定
        self.vel_ = 0
        self.change_goal_flag = True
        self.dis_judge = 0
        
        critic_obs1 = self.env.get_critic_obs()
        critic_obs2 = self.env2.get_critic_obs()
        
        critic_obs = np.concatenate([
            critic_obs1,
            critic_obs2[:18]
        ])
        
        obs = np.concatenate([observation,observation2[:18]])

        if self.control_name.startswith("thrustOmegaPolicy"):
            self.observation_space, self.action_space = self.get_observation_and_action_space()
        else:
        #elif self.control_name == "thrustOmega":
            self.observation_space, self.action_space = self.get_observation_and_action_space()
            self.action_space = self.get_action_space()
        self.env.world.integrate()
        
        self.action = np.concatenate([self.env.action, self.env2.action])
        if self.AquaML:
            return obs, critic_obs
        else:
            return obs

    def close(self,):
        self.env.close()   
        del self.env
        del self.env2
        gc_collect.collect()
        #self.env2.close()  


        
import time
if __name__ == '__main__':


    env = AMP(rew_coeff=rew_coeff_sou)
    state = env.reset()
    for i in range(1000):

        action = env.action_space.sample()

        obs, reward, done, info = env.step(action)
        print(f"uav1 {env.env.position_w}")
        print(f"uav2 {env.env2.position_w}")
        time.sleep(0.05)
        if done:
            break

    env.close()
# if __name__ == '__main__':

#     count = [0, 0]
#     steps = []
#     env = AMP(rew_coeff=rew_coeff_sou,
#               sense_noise='default',
#               # control_name='forceThrustOmega',
#               max_step=2000
#               )

#     for i in range(100):

#         obs = env.reset()
#         # time.sleep(5)
#         for i in range(2000):

#             # action1 = env.env.policy.stepThrustOmega(dynamics=env.env.dynamics, goal=env.env.goal)
#             # action2 = env.env2.policy.stepThrustOmega(dynamics=env.env2.dynamics, goal=env.env2.goal)
#             # action = np.concatenate([action1, action2])
#             action = env.action_space.sample()

#             next_obs, total_reward, done, info = env.step(action)

#             obs = next_obs
#             # time.sleep(0.03)
#             if env.success_flag:
#                 steps.append(i)
#             if done:
#                 break
#         if env.success_flag:
#             count[0] += 1
#         count[1] += 1
#         print(count, steps[-1] if env.success_flag else None)
#     print(np.mean(steps))

#     env.close()
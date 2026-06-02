import os
import copy
import numpy as np
import raisimpy as raisim
import gym
from gym import spaces

import pdb
#import articulated_system
import time


import sys
sys.path.append("/mnt/workspace_fyt/fyt/BIT_raisim_docking/raisim_airdocking")
from controller.quadrotor_control import *
from controller.thrust_omega_control import *
from controller.quad_utils import *
from controller.sensor_noise import *
from controller.thrust_omega_control import *

from env_air_sb3.env_params import *
from env_air_sb3.reward import *
from env_air_sb3.estimater import *
"""
噪声的加入放入了Dynamic中
"""
class quadrotorEnv():
    def __init__(self, file_="./rsc/F450_1009/F450.urdf", sense_noise = None, 
                 name = "F450", control_name = None,first = True, world= None, others={},
                 desired_force=np.zeros(3),
                 reward_type="sou",
                 rew_coeff=dict(),
                 max_step=700,
                 dt=0.01,
                 model_file = "/seed_001/network_evaluate.so",  # TODO
                 ft_noise = False,
                 uav_id = "",
                ):
        #pdb.set_trace()
        raisim.World.setLicenseFile("/home/fyt/.raisim/activation.raisim")
        self.server = False
        self.goal = goal
        self.quadrotor_urdf_file = file_
        self.dt = dt
        self.name = name
        self.world = world
        self.step_count = 0
        self.first = first
        self.others = others
        self.close_flag = False
        self.control_name = control_name
        self.desired_force = desired_force
        self.reward_type = reward_type
        self.rew_coeff = rew_coeff
        self.action = np.zeros(4)
        self.action_prev = np.zeros(4)
        self.crashed = False
        self.sense_noise = sense_noise
        self.max_step = max_step

        self.force_torque = np.zeros(6)
        self.estimate_force = np.zeros(6)
        self.model_file = model_file
        self.ft_noise = ft_noise
        self.thrust_disturbance = np.zeros(3)
        self.torque_disturbance = np.zeros(3)
        #self.env_force_sim = envForce(num, max_step, force_type="static", torque_flag = False)

        self.uav_id = uav_id
        
        
        # self.rew_coeff =  {
        #     "pos": 1., "pos_offset": 0.1, "pos_log_weight": 1., "pos_linear_weight": 0.1,
        #     "effort": 0.01,
        #     "crash": 1.,
        #     "orient": 1., "yaw": 0., "rot": 0., "attitude": 0.,
        #     "spin_z": 0.5, "spin_xy": 0.,
        #     "spin": 0.,
        #     "vel": 0.,
        #     "omega": 0.,
        #     "action_change":0.,
        #     "alpha_a":0.,
        #     "alpha_v":0.,
        #     "alpha_r":0.,
        #     "action_mean":0.,
        #     "thrust_change":0.,
        #     "thrust_mean":0.,
        #     "one_p":0.,
        #     }
        self.startServer()
        self.reset()
        self.init_estimate_force_torque()
        
    
    def startServer(self,): 
        if self.first:
            self.world = raisim.World()
            self.world.setTimeStep(self.dt) #设置模拟器的固定时间步长
            self.server = raisim.RaisimServer(self.world)
            self.world.addGround(material="steel")
            self.server.launchServer(8081)
            self.quadrotor = self.world.addArticulatedSystem(self.quadrotor_urdf_file)
            self.server.focusOn(self.quadrotor)
        else:
            self.quadrotor = self.world.addArticulatedSystem(self.quadrotor_urdf_file)
        self.quadrotor.setName(self.name)
        
    def randomMassAndInertia(self, ):
        mass_urdf = self.quadrotor.getMass()
        mass = 2.0
        scope = random.uniform( mass*0.7 ,  mass*1.4)
        mass = round(scope,3)
        mass_urdf[0] = mass
        inertia_urdf = self.quadrotor.getInertia()
        inertia = np.array([0.0685339,0.08342368,0.1501083])
        
        fun = lambda x :random.uniform(x*0.8,x*1.2)
        tmp = list(map(fun, inertia))
        inertia = np.array(tmp)
        inertia_urdf[0][0][0] = inertia[0]
        inertia_urdf[0][1][1] = inertia[1]
        inertia_urdf[0][2][2] = inertia[2]
        return mass_urdf,  inertia_urdf
        
        
        self.quadrotor.setinertia(inertia_urdf)
        return mass, inertial

    def setQuadrotor(self, others):
        friction = random.uniform(0.1, 0.9)
        restitution = random.uniform(0.1, 0.7)
        # print(f"friction is {friction}")
        # print(f"restitution is  {restitution}")
        if MT:
            self.world.setMaterialPairProp("2Al2", "2Al2", friction, restitution, 0.001)
        self.footFrameIndex = self.quadrotor.getFrameIdxByName("body_joint")
        prop_index1 = self.quadrotor.getFrameIdxByName("prop_joint1")
        prop_index2 = self.quadrotor.getFrameIdxByName("prop_joint2")
        prop_index3 = self.quadrotor.getFrameIdxByName("prop_joint3")
        prop_index4 = self.quadrotor.getFrameIdxByName("prop_joint4")
        self.bodyidx = self.quadrotor.getBodyIdx("base_link")
        self.body_frame = self.quadrotor.Frame.BODY_FRAME
        self.world_frame = self.quadrotor.Frame.WORLD_FRAME
        
        #pdb.set_trace()
        mass, inertia = self.randomMassAndInertia()
        self.quadrotor.setMass(mass)
        self.quadrotor.setInertia(inertia)
        self.mass = sum(mass)
        print(f"mass is {self.mass}")
        self.inertia = np.array([inertia[0][0][0],inertia[0][1][1], inertia[0][2][2]])#np.diagonal(sum(self.quadrotor.getInertia())) # inertia 
        #pdb.set_trace()
        #pdb.set_trace()
        self.dynamics = Dynamics(mass=self.mass, inertia=self.inertia, sense_noise=self.sense_noise, desired_force=self.desired_force)
        if self.control_name == "thrustOmega" or self.control_name == "forceThrustOmega":
            #print(f"control_name is {self.control_name}")
            self.control = OmegaThrustControl(self.dynamics)
            
            # self.action_space = self.control.action_space(dynamics)
            # self.observation_space = self.get_observation_space()
        elif self.control_name == "NonPos":
            self.control = NonlinearPositionController(self.dynamics, force_control=force_control)
        elif self.control_name == "pidThrustOmega":
            #print(f"control_name is xxx pidThrustOmega")
            self.policy = NonlinearPositionController(self.dynamics, force_control=force_control)
            self.control = OmegaThrustControl(self.dynamics)
        elif self.control_name == "thrustOmegaPolicy6": # output is change goal
            #self.goal = 
            self.control = NonlinearPositionController(self.dynamics, force_control=force_control)
        elif self.control_name == "thrustOmegaPolicy3": # output is change goal
            #self.goal = 
            self.action = np.zeros(3)
            self.action_prev = np.zeros(3)
            self.control = NonlinearPositionController(self.dynamics, force_control=force_control)
        elif self.control_name == "velocityYaw": # output is change goal
            #self.goal = 
            self.action = np.zeros(4)
            self.action_prev = np.zeros(4)
            self.control = VelocityYawControl(self.dynamics)
        elif self.control_name.startswith("thrustOmegaPolicy"):
            self.policy = controlThrustOmega(self.model_file)
            self.control = OmegaThrustControl(self.dynamics)
        

        self.prop_index = np.array([prop_index1, prop_index2, prop_index3, prop_index4])
        self.control_flag = control_flag
        prop_vel = 20
        gv = [0, 0, 0,  0.0,  0.0, 0, prop_vel,prop_vel,prop_vel,prop_vel]
        self.quadrotor.setGeneralizedVelocity(gv)
        self.others = others
        #self.reset()

    #后续可添加noise
    def state(self, ):
        self.position_w = self.quadrotor.getPosition(0)
        self.lineVel_w = self.quadrotor.getVelocity(0)
        angVel_w = self.quadrotor.getAngularVelocity(self.bodyidx) #world 
        #pdb.set_trace()
        quan = self.quadrotor.getBaseOrientation()
        self.rot_b = eulerAnglesToRotationMatrix(quan2angle(quan))
        #self.rot_b = self.quadrotor.getFrameOrientation(self.footFrameIndex)  #world坐标系下姿态的表示 
        self.angVel_b = np.array(self.rot_b @ np.mat(angVel_w).T)[:,0]
        self.getLinearAcc()
        self.position_w,self.lineVel_w,self.rot_b,self.angVel_b,self.acc = self.dynamics.sense_noise.add_noise(self.position_w,
                                            self.lineVel_w,
                                            self.rot_b,
                                            self.angVel_b,
                                            self.acc,
                                            self.dt)
        self.dynamics.update_state(self.position_w, self.lineVel_w, self.angVel_b, self.rot_b)

    def getLinearAcc(self,):
        self.acc = (self.lineVel_w - self.last_vel) / self.dt
        self.last_vel = copy.deepcopy(self.lineVel_w)
        self.accelerometer = np.matmul(self.rot_b.T, self.acc + [0, 0, GRAV])

    def step(self, action=None):
        self.action = action
        
        if self.control_name == "thrustOmegaPolicy36":
            self.action = self.policy.step(action)
        elif self.control_name == "thrustOmegaPolicy6":
            self.goal = copy.deepcopy(action)
            thrust, torque = self.control.step(dynamics=self.dynamics, goal=self.goal, action = None, dt=self.dt, flag=self.control_flag)
        elif self.control_name == "thrustOmegaPolicy3":
            self.goal = copy.deepcopy(action)
            thrust, torque = self.control.step(dynamics=self.dynamics, goal=self.goal, action = None, dt=self.dt, flag=self.control_flag)
        elif self.control_name == "forceThrustOmega":
            thrust, torque = self.control.stepForce2(dynamics=self.dynamics, goal=self.goal, action = self.action, dt=self.dt, flag=self.control_flag)
        #动力学更新
        #pdb.set_trace()
        elif self.control_name == "pidThrustOmega":
            self.action = self.policy.stepThrustOmega(dynamics=self.dynamics, goal=self.goal, action = self.action, dt=self.dt, flag=self.control_flag)
            thrust, torque = self.control.step(dynamics=self.dynamics, goal=self.goal, action = self.action, dt=self.dt, flag=self.control_flag)
        # elif self.control_name == "velocityYaw":
        #     #pdb.set_trace()
        #     #self.goal = copy.deepcopy(action)
        #     thrust, torque = self.control.step(dynamics=self.dynamics, goal=self.goal, action = self.action, dt=self.dt, flag=self.control_flag)
        else:
            thrust, torque = self.control.step(dynamics=self.dynamics, goal=self.goal, action = self.action, dt=self.dt, flag=self.control_flag)
        #print(thrust,torque)
        for i in range(len(thrust)):
            self.thrust = thrust[i]
            self.torque = torque[i]
            #仿真环境更新
            self.step_()
            
        #状态更新
        self.state()

        #外力获取
        # self.force_torque = self.contact_check_contact(self.ft_noise)
        # self.dynamics.contact_force = self.force_torque[:3]
        # self.dynamics.contact_torque = self.force_torque[3:]
        
        self.dynamics.contact_force = self.estimate_force[:3]
        self.dynamics.contact_torque = self.estimate_force[3:]
        
        #self.getDesforce()
        #pdb.set_trace()
        self.dynamics.desired_force_world = self.dynamics.rot @ self.dynamics.desired_force
        if False in np.concatenate([self.dynamics.pos < room_box[1], room_box[0] < self.dynamics.pos]):
            #pdb.set_trace()
            self.crashed = True
        else:
            self.crashed = False
        #pdb.set_trace()
        reward, info = self.getReward()
        done = False
        
        if self.step_count > self.max_step or self.find_crash() or self.find_pattern_Done():
            done = True
            #print(f"self.name is {self.name}, self.dynamics.pos is {self.dynamics.pos}")
            #print("done 1")
        # elif self.step_count > 500 and self.position_w[2] < 0.3:
        #     done = True
        #     print("done 2")
        else:
            done = False
        self.estimate_force_torque()
        #pdb.set_trace()
        #print(f"step is {self.step_count}, done is {done}")
        #飞机状态
        observation = np.concatenate([self.position_w - self.goal, 
                                      self.lineVel_w,
                                      self.rot_b.flatten(),
                                      self.angVel_b,
                                      self.force_torque])
        if ft_estimate:
            observation = np.concatenate([self.position_w - self.goal, 
                                      self.lineVel_w,
                                      self.rot_b.flatten(),
                                      self.angVel_b,
                                      self.estimate_force])
        #                             #   -
        #                             #   np.concatenate((self.dynamics.desired_force_world,np.zeros(3)))
                                    #   ]) #估计外力 - 目标外力  

        # self.force_torque-np.concatenate((self.dynamics.desired_force_world,np.zeros(3)))
        self.observation = observation
        self.step_count += 1
        self.action_prev = copy.deepcopy(self.action)
        
        return observation, reward, done, info
    
    def get_critic_obs(self,):
        
        critic_obs = np.concatenate([self.dynamics.pos - self.goal, 
                                      self.dynamics.vel,
                                      self.dynamics.rot.flatten(),
                                      self.dynamics.omega,
                                      self.force_torque])
        return critic_obs

    def find_crash(self,):
        if self.position_w[2] < -0.5 :
            #print("position_w z done")
            return True
        else:
            return False
        # if self.step_count > self.max_step/3 and not np.any(self.env.dynamics.contact_force):
        #     return True
            
    # def find_pattern_Done(self,):
    #     cur_angle = rotationMatrixToEulerAngles(self.rot_b)*(180/np.pi)
    #     if cur_angle[0] > 4 or cur_angle[1] > 4 :
    #         self.cur_angle_limit += 1
    #         if self.cur_angle_limit > 40:
    #             #print("---cur_angle_limit---")
    #             return True
    #     if np.abs(self.position_w[1] - self.goal[1]) > 1.0:
    #         self.pos_y_limit += 1
    #         if self.pos_y_limit > 20:
    #             #print("---pos_y_limit---")
    #             return True
    #     if self.angVel_b[0] > 0.3:
    #         self.angle_b_limit += 1
    #         if self.angle_b_limit/self.max_step > 0.1:
    #             #print("---angle_b_limit---")
    #             return True
    #     if np.abs(self.lineVel_w[1]) > 0.42:
    #         self.vel_limit += 1
    #         if self.vel_limit > self.max_step * 0.3:
    #             #print("---vel_limit---")
    #             return True
    #     else:
    #         return False
           
    def find_pattern_Done(self,):
        #pdb.set_trace()
        cur_angle = rotationMatrixToEulerAngles(self.rot_b)*(180/np.pi)
        if cur_angle[0] > 15 or cur_angle[1] > 15 :
            self.cur_angle_limit += 1
            #pdb.set_trace()
            if self.cur_angle_limit > 80:
                # print(cur_angle)
                # print("---cur_angle_limit---")
                return True
        if np.abs(self.position_w[1] - self.goal[1]) > 1.0:
            self.pos_y_limit += 1
            if self.pos_y_limit > 20:
                #print("---pos_y_limit---")
                return True
        # if self.angVel_b[0] > 0.3:
        #     self.angle_b_limit += 1
        #     if self.angle_b_limit/self.max_step > 0.1:
        #         print("---angle_b_limit---")
        #         return True
        # if np.abs(self.lineVel_w[1]) > 0.42:
        #     self.vel_limit += 1
        #     if self.vel_limit > self.max_step * 0.3:
        #         print("---vel_limit---")
        #         return True
        else:
            return False
           


    def step_(self, ):
        self.dynamics.update_state(self.position_w, self.lineVel_w, self.angVel_b, self.rot_b)
        if self.control_flag == "body":
            thrust_world = np.array(self.rot_b @ np.mat([0.,0., self.thrust]).T)[:,0] 
            #pdb.set_trace()
            """
            外力扰动的加载方式
            """
            #pdb.set_trace()
            if self.estimate_force_disturbance:
                if self.step_count < len(self.force_contact_seg):
                    tmp = self.force_contact_seg[int(self.step_count)] 
                else:
                    #pdb.set_trace()
                    tmp = self.force_contact_seg[int(len(self.force_contact_seg)-(self.max_step - self.step_count)-1)]
                delta_f = tmp[:3] / 4
                delta_tau = tmp[3:]/ 4
            else:
                delta_f = np.zeros(3)
                delta_tau = np.zeros(3)
            if self.uav_id == "uav2":
                delta_f = - delta_f
                delta_tau = -delta_tau
            thrust_world = thrust_world + delta_f
            self.thrust_disturbance = thrust_world
            self.torque_disturbance = self.torque + delta_tau
            self.sim_body_step(thrust_world, self.torque_disturbance)
        elif self.control_flag == "prop":
            final_thrust = []
            for j in range(len(self.thrust)): 
                tmp = np.array(self.rot_b @ np.mat([0.,0.,self.thrust[j]]).T)[:,0]
                final_thrust.append(tmp)
            self.thrust = [[0.,0.,self.thrust[0]], [0.,0.,self.thrust[1]], [0.,0.,self.thrust[2]], [0.,0.,self.thrust[3]]]
            self.sim_prop_step(final_thrust , self.torque)
    
    def getReward(self,):
        #pdb.set_trace()
        #return 0, {}
        if self.reward_type == "sou":
            reward, rew_info = compute_reward_weighted_sou(self.dynamics, self.goal, self.action, self.dt, self.crashed, 
                            rew_coeff=self.rew_coeff, action_prev=self.action_prev)
        elif self.reward_type == "force_track":
            reward, rew_info = compute_reward_force_track(self.dynamics, self.goal, self.action, self.dt, self.crashed, 
                            rew_coeff=self.rew_coeff, action_prev=self.action_prev)
        elif self.reward_type == "sou_force_track":
            reward, rew_info = compute_reward_weighted_force_track(self.dynamics, self.goal, self.action, self.dt, self.crashed, 
                            rew_coeff=self.rew_coeff, action_prev=self.action_prev)
        elif self.reward_type == "None":
            reward, rew_info = 0., {}
        return reward, rew_info

    def contact_check_contact(self, ft_noise=True):
        forces = []
        torques = []
        if self.position_w[2] > 0.5:
            for contact in self.quadrotor.getContacts():
                if self.bodyidx == contact.getlocalBodyIndex():
                    # 三维力的获取
                    force = (contact.getContactFrame().transpose() @ contact.getImpulse().reshape(-1,1)).reshape(1,-1)[0] /self.dt
                    if not contact.isObjectA():
                        force = list(-np.array(force))
                    forces.append(force)

                    #三维力矩的获取
                    torque_pos = contact.get_position()
                    moment_arm = torque_pos - self.position_w
                    torque = np.cross(moment_arm, force)
                    torques.append(torque) 
        if ft_noise:
            noise = np.random.uniform(
                low=0.1,
                high=0.9,
                size=6
            )
            if len(forces) == 0:
                return np.zeros(6) + noise
            else:
                #pdb.set_trace()
                res = list(map(sum, zip(*forces)))
                res.extend(list(map(sum, zip(*torques))))
                #res = res/self.dt
                res = res + noise
                return np.array(res)
              
        if len(forces) == 0:
            return np.zeros(6)
        else:
            #pdb.set_trace()
            res = list(map(sum, zip(*forces)))
            res.extend(list(map(sum, zip(*torques))))
            #res = res/self.dt
            return np.array(res)
     
    def init_estimate_force_torque(self,):
        w = 7
        epsilon  = 1
        K1,K1_K2 = getK(w,epsilon)
        I_b = self.inertia
        v = self.lineVel_w.reshape(-1,1)
        w_vel = self.angVel_b.reshape(-1,1)
        #self.rt = RT(v, w_vel, u, rot, torq_b, K1, K1_K2, I_b)
        # w = 7
        # epsilon  = 1
        # K1,K1_K2 = getK(w,epsilon)
        # v = np.zeros(6).reshape(-1,1)
        # w_vel = np.zeros(3).reshape(-1,1)
        
        #self.rt = New_RT(v, w_vel , I_b = self.inertia * np.eye(3), u = np.array([0,0,0]), R_b = np.eye(3), torq_b = np.zeros(3).reshape(-1,1), K1 = K1, K1_K2 = K1_K2, dt = self.dt,m=self.mass)
        self.rt = RT(v, w_vel , I_b = self.inertia * np.eye(3), u = np.array([0,0,0]), R_b = np.eye(3), torq_b = np.zeros(3).reshape(-1,1), K1 = K1, K1_K2 = K1_K2, dt = self.dt,m=self.mass)
   
    
    def estimate_force_torque(self, ft_noise=True):
        #pdb.set_trace()
        #self.position_w, self.lineVel_w, self.angVel_b, self.rot_b
        self.rt.v = self.lineVel_w.reshape(-1,1)
        self.rt.w_vel = self.angVel_b.reshape(-1,1) 
        #self.dynamics.rt.w_vel = self.omega_last.reshape(-1,1) #np.matmul(np.linalg.inv(self.rot), self.omega).reshape(-1,1) #w_vel from world2body
        self.rt.R_b = self.rot_b
        self.rt.u = np.array([0,0,self.thrust])  #这里就是给到的控制指令，所以不需要再加扰动
        self.rt.torq_b = self.torque.reshape(-1,1) #这里给到的是控制力矩，也不需要加扰动
        estimate_force_tmp = self.rt.getRt()
        self.estimate_force = estimate_force_tmp.reshape(1,-1)[0] 
        """
        if ft_noise and np.any(estimate_force_tmp > 0.1): #力估计器值太小的时候直接被置为0
            #pdb.set_trace()
            noise_force_xy = np.random.uniform(
                    low=0.1,
                    high=0.5,
                    size=2
                )
            noise_force_z = np.random.uniform(
                    low=-0.5,
                    high=0.5,
                    size=1
                )
            noise_force = np.concatenate([noise_force_xy, noise_force_z])
            noise_torque = np.random.uniform(
                    low=0.01,
                    high=0.05,
                    size=3
                )
            # noise_force = np.random.uniform(
            #         low=0.1,
            #         high=0.3,
            #         size=6
            #     ) 
        else:
            #noise_force = np.zeros(3)
            noise_force = np.zeros(3)
            noise_torque = np.zeros(3)
        #pdb.set_trace()
        #self.estimate_force = estimate_force_tmp.reshape(1,-1)[0]
        self.estimate_force = estimate_force_tmp.reshape(1,-1)[0] + np.concatenate([noise_force, noise_torque])
        #self.estimate_force = estimate_force_tmp.reshape(1,-1)[0] + noise_force
        
        #return self.estimate_force
        # forces = []
        # torques = []
        
        #rt = RT(v, w_vel, u, rot, torq_b, K1, K1_K2, I_b)
        """
    
    """
    仿真中无人机质量设为 1.5 kg ，推重比为 1.939 ，对应最大推力约 28.5 N 。
    为模拟执行器不确定性，在控制输入端引入扰动项，其幅值按最大推力与力矩的一定比例设定。
    推力扰动幅值取最大推力的 5% ，即约 ±1.43 N ；力矩扰动幅值取最大力矩的 3% ，即约±0.009N⋅m。
    """
    def thrust_torque_disturbance(self, ):
        m = np.random.uniform(1,5,1)[0]
        #m = 2
        #m = np.random.uniform(1,3,1)[0]
        g = 9.81
        twr = 1.939
        tau_to_f = 0.0104

        f_hover = m * g
        f_max = twr * f_hover
        tau_max = tau_to_f * f_max

        alpha_f = 0.05
        alpha_tau = 0.03

        # 推力扰动：只在机体系 z 轴
        delta_fz = np.random.uniform(-1, 1, 3) * alpha_f * f_max
        #delta_f_body = np.array([0.0, 0.0, delta_fz])

        # 力矩扰动：机体系三轴
        delta_tau_body = np.random.uniform(-1, 1, 3) * alpha_tau * tau_max
    
        # delta_f = np.random.uniform(-1, 1, 3) * alpha_f * f_max      # ≈ ±1.43 N
        # delta_tau = np.random.uniform(-1, 1, 3) * alpha_tau * tau_max  # ≈ ±0.009 N·m
        #pdb.set_trace()
        return delta_fz, delta_tau_body

           
    #加在整个body上
    def sim_body_step(self, thrust, torque, force_pos=np.zeros(3)):
        #pdb.set_trace()
        #but thrust need change
        self.quadrotor.setExternalTorque(self.bodyidx, torque)
        self.quadrotor.setExternalForce(self.bodyidx, self.world_frame, thrust, self.body_frame, force_pos)
        #self.quadrotor.setExternalForce(self.bodyidx, self.body_frame, thrust, self.world_frame, self.position_w)

    #加在四个旋翼上
    def sim_prop_step(self, thrust, torque):
        pos1 = self.prop_tuning(0)
        pos2 = self.prop_tuning(1)
        pos3 = self.prop_tuning(2)
        pos4 = self.prop_tuning(3)
        self.quadrotor.setExternalTorque(self.bodyidx, torque)
        self.quadrotor.setExternalForce(self.bodyidx, self.body_frame, np.array(thrust[0]), self.world_frame, pos1)
        self.quadrotor.setExternalForce(self.bodyidx, self.body_frame, np.array(thrust[1]), self.world_frame, pos2)
        self.quadrotor.setExternalForce(self.bodyidx, self.body_frame, np.array(thrust[2]), self.world_frame, pos3)
        self.quadrotor.setExternalForce(self.bodyidx, self.body_frame, np.array(thrust[3]), self.world_frame, pos4)

    def prop_tuning(self, index):
        prop_pos = self.quadrotor.getPosition(self.prop_index[index]) #+ pos_w
        return prop_pos

    def reset(self,):
        #pattern
        self.cur_angle_limit = 0
        self.pos_y_limit = 0
        self.angle_b_limit = 0
        self.vel_limit = 0
        
        self.last_vel = 0.
        self.setQuadrotor(self.others)
        #pdb.set_trace()
        self.state()
        self.dynamics.update_state(self.position_w, self.lineVel_w, self.angVel_b, self.rot_b)
#        self.dynamics.reset()  # TODO
        self.step_count = 1.
        
        if self.control_name == "pidThrustOmega":
            self.policy.action = np.zeros_like(self.policy.action)
        self.init_estimate_force_torque()
        self.estimate_force_disturbance = random.choice(estimate_force_disturbance)
        if self.uav_id == "uav1":
            self.seg_num = np.random.randint(1, 200)
            # choices = [  1,   8,  10,  14,  16,  26,  38,  42,  54,  55,  72,  79,  88,
            #             98,  99, 100, 104, 105, 110, 111, 112, 118, 120, 125, 132, 141,
            #         144, 153, 155, 158, 164, 178, 184, 185, 188, 190, 191, 199]
            # choices = np.unique(choices)
            # self.seg_num = np.random.choice(choices)
            #seg_num = 199
            print(f"seg_num is {self.seg_num}")
            self.force_contact_seg = force_torque_segments[self.seg_num]

        
        return np.concatenate([self.position_w-self.goal, self.lineVel_w, self.rot_b.flatten(), self.angVel_b,np.zeros(6) ])

    def close(self,):
        #pdb.set_trace()
        self.close_flag = True
        self.server.killServer()
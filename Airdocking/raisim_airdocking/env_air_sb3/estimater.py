import numpy as np
import math
import pdb

class RT():
    def __init__(self, v, w_vel, u, R_b, torq_b, K1, K1_K2, I_b, dt = 0.005,m = 1.5):
        self.dt = dt
        self.I_b = I_b
        self.m = m
        self.g = np.array([0,0,-9.81]).reshape(-1,1)

        self.v = v#np.array([0,0,0]).reshape(-1,1)
        self.w_vel = w_vel
        self.R_b = R_b
        self.torq_b = torq_b
        self.u = u
        
        self.K1 = K1
        self.K1_K2 = K1_K2

        # self.LastA()
        self.last_A = np.zeros(6).reshape(-1,1)
        self.last_r = np.zeros(6).reshape(-1,1)
        self.last_q = np.zeros(6).reshape(-1,1)
        self.last_double_rA = np.zeros(6).reshape(-1,1)
        self.r_integ = np.zeros(6).reshape(-1,1)
        self.q_integ = np.zeros(6).reshape(-1,1)
        self.A_integ = np.zeros(6).reshape(-1,1) #self.last_A  #
        self.double_rA_integ = np.zeros(6).reshape(-1,1) #self.r_integ + self.A_integ*dt #


    def cross(self,x):
        return np.array([0, -x[2][0], x[1][0], x[2][0], 0, -x[0][0], -x[1][0], x[0][0], 0]).reshape(3,3)

    def LastA(self):#thrust 1d, g = [0,0,G].T
        A_0 = (self.R_b @ self.u).reshape(-1,1) +  self.m  * self.g
        A_1 = self.torq_b - self.cross(self.w_vel) @ (self.I_b @ self.w_vel)
        self.last_A = np.concatenate([A_0,A_1])

    def AInteg(self):
        self.A_integ += self.last_A*self.dt

    def LastQ(self):#
        M_q_0 = self.m * self.v
        M_q_1 = self.I_b @ self.w_vel
        M_q = np.concatenate((M_q_0, M_q_1), axis = 0)
        self.last_q = M_q

    def LastDoubleRA(self):
        self.last_double_rA = self.r_integ + self.A_integ

    def RInteg(self):
        self.r_integ += self.last_r * self.dt

    def QInteg(self):
        self.q_integ += self.last_q * self.dt 

    def DoubleRAInteg(self,): 
        self.double_rA_integ += self.last_double_rA * self.dt

    #final r_t
    def getRt(self):
        self.r_t = -self.K1 @ self.r_integ + self.K1_K2 @ (self.q_integ - self.double_rA_integ)
        self.last_r = self.r_t
        self.LastQ()
        self.LastA()
        self.RInteg()
        self.QInteg()
        self.AInteg()
        self.LastDoubleRA()
        self.DoubleRAInteg()
        return self.r_t
 

class New_RT():
    def __init__(self, v, w_vel, u, R_b, torq_b, K1, K1_K2, I_b, dt = 0.005,m = 1.5):
        self.dt = dt
        self.I_b = I_b
        self.m = m
        self.g = np.array([0,0,-9.81]).reshape(-1,1)

        self.v = v#np.array([0,0,0]).reshape(-1,1)
        self.w_vel = w_vel
        self.R_b = R_b
        self.torq_b = torq_b
        self.u = u
        
        self.K1 = K1
        self.K1_K2 = K1_K2

        # self.LastA()
        self.last_A = np.zeros(6).reshape(-1,1)
        self.last_r = np.zeros(6).reshape(-1,1)
        self.last_q = np.zeros(6).reshape(-1,1)
        self.last_double_rA = np.zeros(6).reshape(-1,1)
        self.r_integ = np.zeros(6).reshape(-1,1)
        self.q_integ = np.zeros(6).reshape(-1,1)
        self.A_integ = np.zeros(6).reshape(-1,1) #self.last_A  #
        self.double_rA_integ = np.zeros(6).reshape(-1,1) #self.r_integ + self.A_integ*dt #


    def cross(self,x):
        return np.array([0, -x[2][0], x[1][0], x[2][0], 0, -x[0][0], -x[1][0], x[0][0], 0]).reshape(3,3)

    def LastA(self):#thrust 1d, g = [0,0,G].T
        A_0 = (self.R_b @ self.u).reshape(-1,1)  
        A_1 = self.torq_b - self.cross(self.w_vel) @ (self.I_b @ self.w_vel)
        self.last_A = np.concatenate([A_0,A_1])

    
    def AInteg(self):
        self.A_integ += self.last_A*self.dt

    def LastQ(self):#
        M_q_0 = self.m * self.v
        M_q_1 = self.I_b @ self.w_vel
        M_q = np.concatenate((M_q_0, M_q_1), axis = 0)
        self.last_q = M_q

    def LastDoubleRA(self):
        self.last_double_rA = self.A_integ

    def RInteg(self):
        self.r_integ += self.last_r * self.dt

    def QInteg(self):
        self.q_integ += self.last_q * self.dt 

    def DoubleRAInteg(self,): 
        self.double_rA_integ += self.last_double_rA * self.dt

    #final r_t
    def getRt(self):
        r_raw = -self.K1 @ self.r_integ + self.K1_K2 @ (self.q_integ - self.double_rA_integ)

        alpha = 0.2
        self.r_t = alpha * r_raw + (1 - alpha) * self.last_r   # <-- 极弱平滑

        self.last_r = self.r_t
        self.LastQ()
        self.LastA()
        self.RInteg()
        self.QInteg()
        self.AInteg()
        self.LastDoubleRA()
        self.DoubleRAInteg()
        return self.r_t
 


def getK(w,epsilon):
    K1_K2 = w**2 * np.eye(6)
    K1 = 2*epsilon*w *np.eye(6)
    return K1, K1_K2


def main():
    rot = np.array( [[ 0.75330233, -0.65762393, -0.00814679],
            [ 0.65766085,  0.75330851 , 0.00291395],
            [ 0.00422077 ,-0.00755291 , 0.99996257]])
    dt = 0.005
    w = np.ones(6) * 0.005
    epsilon  = np.ones(6)
    K1,K1_K2 = getK(w,epsilon)

    I_b = np.array([[0.01340, 0, 0], [0, 0.01340, 0],[0, 0, 0.02389]])
    u = 0.05580946
    v = np.zeros(3).reshape(-1,1)
    w_vel = np.zeros(3).reshape(-1,1)
    
    torq_b = np.array([-1.03745597e-04,  1.05859949e-04,  3.77220161e-05]).reshape(-1,1)
    t = 1
    q_0 = np.zeros(6).reshape(-1,1)
    r_0 = np.zeros(6).reshape(-1,1)
    m = 1.5
    #v, w_vel, u, R_b, torq_b, K1, K1_K2, I_b, dt = 0.005,m = 1.5):
    
    rt = RT(v, w_vel, u, rot, torq_b, K1, K1_K2, I_b)
    for i in range(5):
        res = rt.getRt()
        print(f"finish!!!!!!!!!!!!!!!!!!!!!!!!{i}+  {res}")


if __name__ == "__main__":
    main()

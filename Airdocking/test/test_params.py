
import os
"""
miql
"""
model_path= "/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/miql/model/0114_Miql_ours_numQs4_successRatio07_mergeOnOff_evalUpdate50/6500/"

"""
train_new for 
ft_estimate
MT
estimate_force_disturbance
"""
pre = "/mnt/workspace_fyt/trans_iql/offline_learn/AlignIQL/Airdocking/train/states/2026"
#Miql_estimateF_MT_data4+6_envTTF 27000
#model_path = pre + "/0107/Miql_estimateF_MT_data4+6_envTTF/AirDocking-v6/42/27000/"

# #Miql_estimateF_MT_data4+6_envTTT  16000
# model_path = pre + "/0107/Miql_estimateF_MT_data4+6_envTTT/AirDocking-v6/42/16000/"

# # Miql_estimateF_MT_data4+6+7_envTTT	20000
# model_path = pre + "/0107/Miql_estimateF_MT_data4+6+7_envTTT/AirDocking-v6/42/20000/"

# # Miql_estimateF_MT_data4+6+7_envTTF	20750
model_path = pre + "/0107/Miql_estimateF_MT_data4+6+7_envTTF/AirDocking-v6/42/20750/"

# # Miql_estimateF_MT_data6+7_envTTF	21000
# model_path = pre + "/0107/Miql_estimateF_MT_data6+7_envTTF/AirDocking-v6/42/21000/"

# # Miql_estimateF_MT_data6+7_envTTT	17000
# model_path = pre + "/0107/Miql_estimateF_MT_data6+7_envTTT/AirDocking-v6/42/17000/"

# # Miql_estimateF_MT_data6_envTTF	13000
# model_path = pre + "/0107/Miql_estimateF_MT_data6_envTTF/AirDocking-v6/42/13000/"

# # Miql_estimateF_MT_data7_envTTT	4000
# model_path = pre + "/0107/Miql_estimateF_MT_data7_envTTT/AirDocking-v6/42/4000/"

# # Miql_estimateF_MT_data6_envTTF_offRatio0.4_sR0.75	13125
# model_path = pre + "/0107/Miql_estimateF_MT_data6_envTTF_offRatio0.4_sR0.75/AirDocking-v6/42/13125/"

# # Miql_estimateF_MT_data6_envTTF_offRatio0.8_sR0.75	15250
#model_path = pre + "/0107/Miql_estimateF_MT_data6_envTTF_offRatio0.8_sR0.75/AirDocking-v6/42/15250/"

model_path = pre + "/0204/modeldata8+9+10_envTTTrandomM41k__data9+11+12_envTTTrandomM15_offRatio05_sR05/AirDocking-v6/42/13625/"
#model_path = pre +  "/0204/model20750__data9+11+12_envTTTrandomM15_offRatio05_sR05/AirDocking-v6/42/30625/"


#20260212  
# 0210_model13625__data14_envTTTseg8_2_offR05_sr01
model_path = pre + "/0210/0210_model13625__data14_envTTTseg8_2_offR05_sr01/AirDocking-v6/42/6875/"

# data13+14_envTTTseg8_2_offR05_sr01 
#model_path = pre + "/0210/data13+14_envTTTseg8_2_offR05_sr01/AirDocking-v6/42/37250/"

# # #data14_envTTTseg8_2_offR05_sr02 33625 
#model_path = pre + "/0210/data14_envTTTseg8_2_offR05_sr02/AirDocking-v6/42/33625/"

# # #model13625__data13+14_envTTTseg8_2_offR05_sr01 18750
#model_path = pre + "/0210/model13625__data13+14_envTTTseg8_2_offR05_sr01/AirDocking-v6/42/18750/"

"""
训练时加入多种噪声也保留有不加噪声的数据
"""
#model_path = pre + "/0212/data4_9_14_seg8_2_off08_sr08/AirDocking-v6/42/60000/"
#model_path = pre + "/0212/data9_14_seg8_2_off08_sr08/AirDocking-v6/42/57000/"
#model_path = pre + "/0212/data9_14_seg8_2_off06_sr07/AirDocking-v6/42/58125/"
#model_path = pre + "/0212/data9_14_seg8_2_off05_sr05/AirDocking-v6/42/58000/"
#model_path = pre + "/0212/data4_9_14_seg8_2_off05_sr05/AirDocking-v6/42/58625/"


"""
噪音与非噪音数据同时包含，且训练环境中包含有扰动和无扰动等多种情况
接触的外力大小设置不同，有1.5N和0.5N
"""
model_path = pre + "/0225/0225_model0212Sim60k_data4_9_14_seg8_2_off08_sr08__envRanEFDALLStepForce15/AirDocking-v6/42/59000/"
#model_path = pre + "/0225/data4_9_14_seg8_2_off08_sr08__envRanEFDALLStepForce15/AirDocking-v6/42/38000/"
#model_path = pre + "/0225/data4_9_14_seg8_2_off08_sr08__envRanEFDALLStepForce15/AirDocking-v6/42/44625/"
#model_path = pre + "/0225/data4_9_14_seg8_2_off08_sr08__envRanEFDALLStep/AirDocking-v6/42/40625/"
model_path = pre + "/0225/0225_model0212Sim60k_data4_9_14_seg8_2_off08_sr08__envRanEFDALLStep/AirDocking-v6/42/48750/"
model_path = pre + "/0225/0225_model0212Sim60k_data4_9_14_seg8_2_off08_sr08__envRanEFD/AirDocking-v6/42/29125/"
#model_path = pre + "/0225/0225_model0212Sim26375_data4_9_14_seg8_2_off08_sr08__envRanEFD/AirDocking-v6/42/26500/"
#model_path = pre + "/0225/data4_9_14_seg8_2_off08_sr08__envRanEFD/AirDocking-v6/42/35750/"


# 0305训练模型
model_path =  pre + "/0305/data17_of06_sr04__envNoEFD_att15/AirDocking-v6/42/10000/"
model_path =  pre + "/0305/data16_of06_sr08__envNoEFD_att15/AirDocking-v6/42/47000/"
model_path =  pre + "/0305/data17_of06_sr08__envNoEFD_att15/AirDocking-v6/42/42625/"
model_path =  pre + "/0305/data16_of05_sr02__envNoEFD_att15/AirDocking-v6/42/27625/"
#以上模型是针对新收集的pid数据来完成的，他们主要针对V7进行数据收集，但是在V6上进行在线收集和评估。
# model_path =  pre + "/0305/data5+6+7+14+15_of07_sr07__envNoEFD_att15/AirDocking-v6/42/27375/"
# model_path =  pre + "/0305/data6+7+14_of07_sr07__envNoEFD_att15/AirDocking-v6/42/31625/"
# model_path =  pre + "/0305/0225M49750_data15_of05_sr05__envNoEFD_att15/AirDocking-v6/42/5000/"
# model_path =  pre + "/0305/0225M49750_data15_of05_sr05__envNoEFD_att15/AirDocking-v6/42/19750/"
# model_path =  pre + "/0305/0225M49750_data15_of05_sr05__envNoEFD_att12/AirDocking-v6/42/10625/"
# model_path =  pre + "/0305/0225M49750_data15_of05_sr05__envNoEFD_att12/AirDocking-v6/42/22375/"
# model_path =  pre + "/0305/0225M49750_data15_of05_sr05__envNoEFD_att08/AirDocking-v6/42/18875/"
# model_path =  pre + "/0305//AirDocking-v6/42//"

model_path = pre + "/0310/0310_M27625_data18_0f05sr08__att30EnvV7/AirDocking-v7/42/13125/"
model_path = pre + "/0310/0310_data18_0f05sr08__att30EnvV7/AirDocking-v7/42/10750/"

model_path = pre + "/0316/0316_0311Blue25k_data16+18+22_env7/AirDocking-v7/42/19000/"


print(model_path)
sense_noise = "self_define_hard_0301" #"default" #"self_define_hard_0301" #"self_define_hard_05" #None #"default"
print(f"sense_noise is {sense_noise}")
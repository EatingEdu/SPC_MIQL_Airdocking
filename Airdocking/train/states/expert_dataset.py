reply = ["/mnt/workspace_fyt/fyt/BIT_raisim_docking/raisim_airdocking/dataset/ExpertAirDocking/sense_noise_default/0801_planPid_attTwo20500_maxStep5000/success",
               "/mnt/workspace_fyt/fyt/BIT_raisim_docking/raisim_airdocking/dataset/ExpertAirDocking/ppo_dataset/sense_noise_none/0711_forcollect_500_maxStep5000/success/"]

# reply2  data
reply2 = ["/mnt/workspace_fyt/fyt/BIT_raisim_docking/raisim_airdocking/dataset/ExpertAirDocking/sense_noise_default/0801_planPid_attTwo20500_maxStep5000/success",
               "/mnt/workspace_fyt/fyt/BIT_raisim_docking/raisim_airdocking/dataset/ExpertAirDocking/ppo_dataset/sense_noise_none/0711_forcollect_500_maxStep5000/success/",
               "/mnt/workspace_fyt/fyt/BIT_raisim_docking/raisim_airdocking/dataset/ExpertAirDocking/ppo_dataset/sense_noise_none/07112_forcollect_extension_500_maxStep5000/success/"]

reply3 = ["/mnt/workspace_fyt/fyt/BIT_raisim_docking/raisim_airdocking/dataset/ExpertAirDocking/sense_noise_default/0801_planPid_attTwo20500_maxStep5000",
               "/mnt/workspace_fyt/fyt/BIT_raisim_docking/raisim_airdocking/dataset/ExpertAirDocking/ppo_dataset/sense_noise_none/0711_forcollect_500_maxStep5000/",
               "/mnt/workspace_fyt/fyt/BIT_raisim_docking/raisim_airdocking/dataset/ExpertAirDocking/ppo_dataset/sense_noise_none/07112_forcollect_extension_500_maxStep5000/"]

replySingle = ["/mnt/workspace_fyt/fyt/BIT_raisim_docking/raisim_airdocking/dataset/ExpertAirDocking/sense_noise_default/0801_planPid_attTwo20500_maxStep5000/success"]

reply4 = ["/mnt/workspace_fyt/fyt/BIT_raisim_docking/raisim_airdocking/dataset/ExpertAirDocking/sense_noise_default/0801_planPid_attTwo20500_maxStep5000/success",
          "/mnt/workspace_fyt/fyt/BIT_raisim_docking/raisim_airdocking/dataset/ExpertAirDocking/ppo_dataset/sense_noise_none/0711_forcollect_500_maxStep5000/success/",
          "/mnt/workspace_fyt/iql_learn/implicit_q_learning/Airdocking/test/test_data/0829_mixPPOPlanPidAttTwo20onlySuccess_souContactVelRandom0823/15000/sense_noise_default/0906_contactVelRandom0823_200/success"]

#0918 dataset
reply5 = ["/mnt/workspace_fyt/fyt/BIT_raisim_docking/raisim_airdocking/dataset/ExpertAirDocking/sense_noise_default/env_AMP_sample_contact_velRandom_0918/0918_attTwo30Angle50_posRandomY15XZ05_vel01AngleVel02_200_maxStep5000/success",
          "/mnt/workspace_fyt/fyt/BIT_raisim_docking/raisim_airdocking/dataset/ExpertAirDocking/sense_noise_None/env_AMP_sample_contact_velRandom_0918/0918_attTwo30Angle50_posRandomY15XZ05_vel01AngleVel02_200_maxStep5000/success",
          "/mnt/workspace_fyt/fyt/BIT_raisim_docking/raisim_airdocking/dataset/ExpertAirDocking/sense_noise_selfDefineHard/env_AMP_sample_contact_velRandom_0918/0918_attTwo30Angle50_posRandomY15XZ05_vel01AngleVel02_200_maxStep5000/success",
          "/mnt/workspace_fyt/fyt/BIT_raisim_docking/raisim_airdocking/dataset/ExpertAirDocking/ppo_dataset/sense_noise_None/env_AMP_sample_contact_velRandom_0918/0918_attTwo30Angle50_posRandomY15XZ05_vel01AngleVel02_200_maxStep5000/success",
          "/mnt/workspace_fyt/fyt/BIT_raisim_docking/raisim_airdocking/dataset/ExpertAirDocking/ppo_dataset/sense_noise_default/env_AMP_sample_contact_velRandom_0918/0918_attTwo30Angle50_posRandomY15XZ05_vel01AngleVel02_200_maxStep5000/success"
          ]

reply6 = ["/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/dataForTrain/6500_F_MT__200/success"]


reply7 = ["/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/dataForTrain/6500_F_dis_MT__200/success"]

# 整理了外力加入扰动的数据

 
reply9 = ["/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/dataForTrain/20750ft_noise_EstimateForceTTFNoise0109_newReward_num_200/success",
          "/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/dataForTrain/20750ft_noise_EstimateForceTTFNoise0105_newReward_num_200/success",
          "/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/dataForTrain/20750ft_noise_EstimateForceTTFNoise0103_newReward_num_200/success"]

 
reply11 = ["/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/dataForTrain/41000ft_noise_0204_2012_ForceTorqueTTTmRandom15_eatimateNo_num_200/success"]

reply12 = ["/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/dataForTrain/20750ft_noise_0204_2012_ForceTorqueTTTmRandom15_eatimateNo_num_200/success"]

#加入外力干扰后，13625模型获取到的数据，可以尝试将该数据与pid的控制数据结合进行训练，提升稳定性。
reply13 = ["/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/dataForTrain/13625_F_MT__0209_13625_force_seg_choice200/success"]


reply14 = ["/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/dataForTrain/0209_pid_force_seg8_2150/success"]


reply15 = ["/mnt/workspace_fyt/fyt/BIT_raisim_docking/raisim_airdocking/dataset/ExpertAirDocking/sense_noise_default/0801_planPid_attTwo20500_maxStep5000",
            "/mnt/workspace_fyt/fyt/BIT_raisim_docking/raisim_airdocking/dataset/ExpertAirDocking/ppo_dataset/sense_noise_none/0711_forcollect_500_maxStep5000"]

reply16 = ["/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/dataForTrain/0305_attRan_env100/success"]

reply17 = ["/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/dataForTrain/0305_pid_rand_uav1_att100/success",
           "/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/dataForTrain/0305_pid_rand_uav1_att150/success"]

reply18 = ["/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/dataForTrain/0310/data16_of05_sr02__envNoEFD_att15_27625__envV7100"]

#教会单机随机位置飞，这里的数据不仅限于对接，只是为了随机飞
reply19 = ["/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/dataForTrain/0316_attRan_env_noCrash50",
           "/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/dataForTrain/0316_attRan_env_noCrash2_50"]

#随机飞的对接,当然也包含了一些没有对接成功的数据
reply20 = ["/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/dataForTrain/0316_attRan_env_Randm2_Docking50",
           "/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/dataForTrain/0316_attRan_env_Randm_Docking2_50"]

#随机初始位置的对接，对接成功的数据
reply21 = ["/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/dataForTrain/0316_attRan_env_Randm_Docking2_50/success"]

#在速度上加入随机
reply22 = ["/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/dataForTrain/0316_attRan_env_RandmVel3_200/success"]

#是由专家策略生成的,包含不同的噪声数据
reply23 = ["/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/dataForTrain/0316/0316_0311Blue25k_data16+18+22_env7_19000__envV8Noise0301_100",
           "/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/dataForTrain/0316/0316_0311Blue25k_data16+18+22_env7_19000__envV8Noise05_100",
           "/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/dataForTrain/0316/0316_0311Blue25k_data16+18+22_env7_19000__envV8Att2010Noise05_100"]

reply24 = ["/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/dataForTrain/0316/0316_0311Blue25k_data16+18+22_env7Vel0102Noise05_30k_100"]

reply25 = ["/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/collect_dataByPPO/10",
           "/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/collect_dataByPPO/20",]

reply26 = [
           "/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/collect_dataByPPO/30",
           "/mnt/workspace_fyt/gitdocking_rl/offline_learn/SPC_MIQL/AlignIQL/Airdocking/collect_dataByPPO/50"]
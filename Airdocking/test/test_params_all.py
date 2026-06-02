#expert_path = "/mnt/workspace_fyt/fyt/BIT_raisim_docking/raisim_airdocking/dataset/Joint200"
# model_path = "/mnt/workspace_fyt/trans_iql/offline_learn/AlignIQL/Airdocking/iql/0911/0911_replySingle_envv0_1726064056646/AirDocking-v0/110869/23000/"
# model_path = "/mnt/workspace_fyt/trans_iql/offline_learn/AlignIQL/Airdocking/iql/0911/0911_replySingle_envV11726062960483/AirDocking-v1/867184/498000/"
# model_path = "/mnt/workspace_fyt/trans_iql/offline_learn/AlignIQL/Airdocking/iql/0922/0922_reply4_noBC_CriticAfFalse_recoverMLP_envv2_1726995636959/AirDocking-v2/443695/16000/"


# # Align_iql model test
# # model_path = "/mnt/workspace_fyt/trans_iql/offline_learn/AlignIQL/Airdocking/Align_iql/model/0918/0918_test_envv2_1726664915078/AirDocking-v2/318027/72000/"
# # model_path = "/mnt/workspace_fyt/trans_iql/offline_learn/AlignIQL/Airdocking/Align_iql/model_finetuning/0922/0922_testmax100K_envv2_1726993688592/AirDocking-v2/839506/offline/34000/"
# model_path = "/mnt/workspace_fyt/trans_iql/offline_learn/AlignIQL/Airdocking/Align_iql/model_finetuning/0923/0923_testmaxoff30kOn100k_envv2_1727097137919/AirDocking-v2/922775/offline/12000/"

# # load online iql+sac
# model_path = "/mnt/workspace_fyt/trans_iql/offline_learn/AlignIQL/Airdocking/train/states/0924/test_iql_online_sac2/AirDocking-v2/42/4000/"
# model_path = "/mnt/workspace_fyt/trans_iql/offline_learn/AlignIQL/Airdocking/Align_iql/model_finetuning/0923/0923_testmaxoff30kOn100k_envv2_1727097137919/AirDocking-v2/922775/online/62000/"



# 20250113 test
"""
Align_iql
"""
#model_path = "/mnt/workspace_fyt/trans_iql/offline_learn/AlignIQL/Airdocking/train/states/0109/0109_Align_ours/AirDocking-v2/42/12000/" 
#reply4 
#model_path = "/mnt/workspace_fyt/trans_iql/offline_learn/AlignIQL/Airdocking/train/states/0114/reply4_0114_Align_ours/AirDocking-v2/42/11000/"


"""
iql
"""
#model_path = "/mnt/workspace_fyt/trans_iql/offline_learn/AlignIQL/Airdocking/train/states/0109/0109_iql_ours/AirDocking-v2/42/54000/"
#reply4
#model_path= "/mnt/workspace_fyt/trans_iql/offline_learn/AlignIQL/Airdocking/train/states/0114/reply4_0114_iql_ours/AirDocking-v2/42/27000/"

#bc
model_path = "/mnt/workspace_fyt/trans_iql/offline_learn/AlignIQL/Airdocking/train/states/0109/0109_bc_ours/AirDocking-v2/42/28000/"
model_path = "/mnt/workspace_fyt/trans_iql/offline_learn/AlignIQL/Airdocking/train/states/0522/0522_bc_/AirDocking-v2/42/7000/"

# Miql
#model_path = "/mnt/workspace_fyt/trans_iql/offline_learn/AlignIQL/Airdocking/train/states/0109/0109_Miql_ours/AirDocking-v2/42/6000/"

#reply4
#model_path = "/mnt/workspace_fyt/trans_iql/offline_learn/AlignIQL/Airdocking/train/states/0114/reply4_0114_Miql_ours/AirDocking-v2/42/20000/"

#这个模型用的也是reply4训练的
model_path = "/mnt/workspace_fyt/trans_iql/offline_learn/AlignIQL/Airdocking/train/states/0114/0114_Miql_ours_numQs4_successRatio07_mergeOnOff_evalUpdate50/AirDocking-v2/42/6500/"

print(model_path)
sense_noise = "default" #"default" #"self_define_hard_0301" #"self_define_hard_05" #None #"default"
print(f"sense_noise is {sense_noise}")
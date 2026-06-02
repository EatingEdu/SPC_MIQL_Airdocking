"""
Convert Flax actor parameters to ARM-compatible npz format
"""
import os
import numpy as np
import flax
import pdb

def load_flax_actor(actor_msgpack_path):
    """
    加载 Flax 保存的 actor.msgpack
    """
    with open(actor_msgpack_path, "rb") as f:
        state_dict = flax.serialization.msgpack_restore(f.read())
    params = state_dict["params"]
    return params

def save_for_arm(actor_msgpack_path, out_dir):
    """
    解析 Flax actor 参数并保存为 npz 格式
    """
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    # 1️⃣ 加载 Flax actor 参数
    params = load_flax_actor(actor_msgpack_path)

    # 2️⃣ flatten 参数（关键修改）
    def flatten_dict(d, parent_key=""):
        items = {}
        for k, v in d.items():
            new_key = parent_key + "_" + k if parent_key else k

            if isinstance(v, dict):
                items.update(flatten_dict(v, new_key))
            else:
                items[new_key] = np.array(v, dtype=np.float32)

        return items

    flat_params = flatten_dict(params)

    # 3️⃣ 保存为 npz 文件
    out_path = os.path.join(out_dir, "actor_arm.npz")
    np.savez(out_path, **flat_params)

    print(f"[INFO] Actor parameters saved for ARM: {out_path}")

    # 打印保存的参数形状（方便检查）
    for k, v in flat_params.items():
        print(k, v.shape)

    return out_path

if __name__ == "__main__":
    pre = "/mnt/workspace_fyt/trans_iql/offline_learn/AlignIQL/Airdocking/train/states/2026"
    model_path = pre + "/0107/Miql_estimateF_MT_data4+6+7_envTTF/AirDocking-v6/42/20750/"
    #model_path = pre + "/0204/modeldata8+9+10_envTTTrandomM41k__data9+11+12_envTTTrandomM15_offRatio05_sR05/AirDocking-v6/42/13625/"
    model_path = pre + "/0225/0225_model0212Sim60k_data4_9_14_seg8_2_off08_sr08__envRanEFDALLStep/AirDocking-v6/42/48750/"
    #model_path = pre + "/0225/0225_model0212Sim60k_data4_9_14_seg8_2_off08_sr08__envRanEFD/AirDocking-v6/42/29125/"

    model_path =  pre + "/0305/data16_of06_sr08__envNoEFD_att15/AirDocking-v6/42/47000/"
    #model_path =  pre + "/0305/data16_of05_sr02__envNoEFD_att15/AirDocking-v6/42/27625/"
    #model_path = pre + "/0306/data16+17_of06_sr08__envNoEFD_att15EnvV7_20/AirDocking-v6/42/55000/"
    
    model_path = pre + "/0310/0310_M27625_data18_0f05sr08__att30EnvV7/AirDocking-v7/42/13125/"
    #model_path = pre + "/0310/0310_data18_0f05sr08__att30EnvV7/AirDocking-v7/42/10750/"

    model_path = pre + "/0311/0311_msiql_data16_ofr05sr05_env7/AirDocking-v7/42/11250/"
    
    model_path = pre + "/0311/0311_msiql_data16+18_ofr05sr07_env7/AirDocking-v7/42/14625/"
    
    
    model_path = pre + "/0316/0316_0311Blue25k_data16+18+22_env7/AirDocking-v7/42/30000/"
    
    model_path = pre + "/0317/0317_0316_19k_data16+18+22+23___ofr05sr05Env8Att2010Noise05/AirDocking-v8/42/29750/"
    
    #model_path = pre + "/0317/0317_0316_30k_data23+24___ofr05sr05Env8Att2010Noise05/AirDocking-v8/42/28000/"
    
    #0319 model
    model_path = pre + "/0319/0319_M19_data16+21+23+25___ofr05sr05Env8Att2010Noise05100hz/AirDocking-v8/42/11250/"
    model_path = pre + "/0319/0319_data16+21+23+25___ofr05sr05Env8Att2010Noise05/AirDocking-v8/42/29875/"
    model_path = pre + "/0319/0319_M19_data21+25___ofr05sr05Env8Att2010Noise05100hz/AirDocking-v8/42/20875/"
    
    #model_path = pre + "/0319/0319_data16-18+21+25___ofr05sr05c0_Env8Att2010Noise0550hz/AirDocking-v8/42/18500/"
    #model_path = pre + "/0319/0319_data16-18+21+25___ofr05sr05c0_Env8Att2010Noise0550hz/AirDocking-v8/42/20500/"
    model_path = pre + "/0319/0319_M19_data16+21+23+25___ofr05sr05c0_Env8Att2010Noise0550hz/AirDocking-v8/42/23000/"
    model_path = pre + "/0319/0319_M19_data16+21+23+25___ofr05sr05c-1_Env8Att2010Noise0550hz/AirDocking-v8/42/21750/"
    model_path = pre + "/0319/0319_M19_data16+21+23+25___ofr05sr05Env8Att2010Noise0550hz/AirDocking-v8/42/24250/"
    model_path = pre + "/0321/0321_data25_M28k___ofr05sr05c0_Env8Att2010_vel0102_Noise05200hz/AirDocking-v8/42/2000/"
    model_path = pre + "/0321/0321_data25_M28k___ofr05sr05c0_Env8Att3020_vel0102_Noise05200hz/AirDocking-v8/42/20000/"
    
    #model_path = pre + "/0321/0321_data23_24_M28k___ofr05sr05c0_Env9_posC1.2_Noise05100hz/AirDocking-v9/42/13875/"
    #model_path = pre + "/0321/0321_data23_24_M28k___ofr05sr05c0_Env9_posC1.2_Noise0550hz/AirDocking-v9/42/18000/"
    #model_path = pre + "/0321/0321_data23_24_M28k___ofr05sr05c-1_Env9_posC1.2_Noise0550hz/AirDocking-v9/42/20500/"
    #model_path = pre + "/0321/0321_data16_21-24_M28k___ofr05sr05c-1_Env9_posC1.2_Noise0550hz/AirDocking-v9/42/12875/"
    #model_path = pre + "/0322/0322_data16_21-24_M28k___ofr05sr07c-1_Env8_posC1.2_Noise0550hz/AirDocking-v8/42/6000/"
    #model_path = pre + "/0322/0322_data16_21-24_M28k___ofr05sr05c-1_Env8_posC1.2_Noise0550hz/AirDocking-v8/42/4750/"
    
    actor_msgpack_path = model_path + "actor.msgpack"  # Flax 保存的 actor.msgpack
    out_dir = "./0322/"+model_path.split("/")[-5]+"__"+model_path.split("/")[-2]+"_output_arm_params"
    save_for_arm(actor_msgpack_path, out_dir)
    print(f"{out_dir}   finished !!1")

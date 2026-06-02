Airdocking_version = {
    "AirDocking-v00": "AMP_sample_sou",
    "AirDocking-v1": "AMP_sample_contact_velRandom_0823",
    "AirDocking-v2": "AMP_sample_contact_velRandom_0918", # pos Y:0.15 XZ:0.05
    "AirDocking-v0": "AMP_sample_contact_velRandom_0113",
    "AirDocking-v3": "AMP_sample_contact_velRandom_0113_none",
    "AirDocking-v4": "AMP_sample_contact_velRandom_0113_attrot1None",
    "AirDocking-v5": "AMP_sample_contact_velRandom_0113_attNone",
    "AirDocking-v6": "AMP_sample_contact_velRandom_0113_xz05rot1None",
    "AirDocking-v7": "AMP_sample_contact_velRandom_0305_attRan",
    "AirDocking-v8": "AMP_sample_contact_velRandom_0316_RanPos",
    "AirDocking-v9": "AMP_sample_contact_0321",
}

"""
AirDocking-v0 & AirDocking-v1
v0与v1有较大区别：
1.包括对接上的速度：当发生接触进行判断卡住回退的时候，v1的回退速度更低，0.03m/s，v0速度更高，0.3m/s
2.对接判断不同，self.dis_judge v0认为大于300即为完全对接，v1认为需要达到400次以上；
3.v0中还保留有getreward（），其实也没有用到；
4.对接的判定，在


AirDocking-v1 & AirDocking-v2
v1与v2的差别主要是在位置的随机范围大小部分,
0823的随机初始化范围更大, xz的随机位置在(-0.15, 0.15)
0918的随机初始化范围更小, xz的随机位置在(-0.05, 0.05)
其他内容上完全一致


AirDocking-v0 & AirDocking-v1
v0:AMP_sample_contact_velRandom_0113
v1:AMP_sample_contact_velRandom_0823
v2:AMP_sample_contact_velRandom_0918
v0与v1的差别主要是在姿态的随机范围大小部分,
v0在姿态上不做随机

AirDocking-v0 & AirDocking-v3
v0:AMP_sample_contact_velRandom_0113
v1:AMP_sample_contact_velRandom_0823
v2:AMP_sample_contact_velRandom_0918
v3:AMP_sample_contact_velRandom_0113_none
v0与v3的差别主要是速度与角速度上
v3的速度与角速度随机也为0
"""
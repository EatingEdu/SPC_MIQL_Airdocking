#from configs import td_config
import ml_collections
from ml_collections.config_dict import config_dict


def get_config():
    #config = td_config.get_config()
    config = ml_collections.ConfigDict()
    config.model_cls = "SACLearner"

    config.temp_lr = 1e-4
    config.actor_lr = 1e-4
    config.critic_lr = 1e-4

    config.hidden_dims = (512, 256)
    config.init_temperature = 1.0
    config.target_entropy = config_dict.placeholder(float)

    config.backup_entropy = True
    config.discount = 0.99

    config.num_qs = 2

    config.tau = 0.005
    return config

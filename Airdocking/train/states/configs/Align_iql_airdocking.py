import ml_collections

def get_config():
    config = ml_collections.ConfigDict()
    config.model_cls = "ALIGNIQLLearner"
    config.actor_lr = 3e-4
    config.value_lr = 3e-4
    config.critic_lr = 3e-4
    config.T = 5
    config.N = 64
    config.M = 0
    config.actor_dropout_rate = 0.1
    config.actor_num_blocks=3
    #    config.actor_weight_decay=None,
    config.actor_tau=0.001
    config.actor_layer_norm=True
    config.value_layer_norm=True
    config.critic_hyperparam = 0.7
    #    config.actor_architecture='ln_resnet',
    #    config.critic_objective='expectile',
    config.beta_schedule='vp'
    #    config.actor_objective='bc',
    #config.decay_steps= int(4e6), #Change this to int(4e6) for (2) (because you are finetuning actor)
    #    config.actor_layer_norm=True,
    config.use_multiplier = False
    return config
import ml_collections

def get_config():
    config = ml_collections.ConfigDict()
    config.model_cls = "MSIQLLearner"
    config.actor_lr = 3e-4
    config.value_lr = 3e-4
    config.critic_lr = 3e-4

    config.hidden_dims = (512, 256)

    config.discount = 0.99   # 这里的discount可以尝试做一个变化调整
    opt_decay_schedule = 'cosine'
    config.tau = 0.005  # For soft target updates.
    
    config.expectile = 0.9  # The actual tau for expectiles.
    config.temperature = 1.0

    # num_qs这个是新设计的参数，可调节
    # 原来的iql有这个值，但是没有用到，后面对这个参数做了开发，考虑从这里做文章
    config.num_qs = 4#7 #4
    config.smooth_c = -1. #-2 , -1
    config.c_lr = 1e-4

    #config.anchor_weight = 0.01

    #config.batch_size = 1024
    return config
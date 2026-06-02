import ml_collections

def get_config():
    config = ml_collections.ConfigDict()
    config.model_cls = "IQLLearner"
    config.actor_lr = 3e-4
    config.value_lr = 3e-4
    config.critic_lr = 3e-4

    config.hidden_dims = (512, 256)

    config.discount = 0.99   # 这里的discount可以尝试做一个变化调整
    opt_decay_schedule = 'cosine'
    config.tau = 0.005  # For soft target updates.
    
    config.expectile = 0.9  # The actual tau for expectiles.
    config.temperature = 3.0

    

    #config.batch_size = 1024
    return config
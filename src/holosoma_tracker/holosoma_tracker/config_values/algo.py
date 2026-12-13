"""Algorithm presets of the Holosoma trackers.

``holosoma_local_ppo``: ``TrackerPPO`` with the Holosoma-Local networks. ``holosoma_local_fast_sac``:
``TrackerFastSAC``, the learner of ``exp:holosoma-local-fastsac``. ``holosoma_global_ppo``: ``GlobalPPO``, the core PPO
with the Holosoma-Global transformer actor (and its auxiliary losses) and MLP critic.
"""

from __future__ import annotations

from holosoma.config_types.algo import LayerConfig, ModuleConfig, OptimizerConfig, PPOModuleDictConfig
from holosoma_tracker.agents.config import (
    GlobalPPOAlgoConfig,
    GlobalPPOConfig,
    TrackerFastSACAlgoConfig,
    TrackerFastSACConfig,
    TrackerPPOAlgoConfig,
    TrackerPPOConfig,
    TransformerConfig,
)

_HIDDEN_DIMS = [2048, 2048, 1024, 1024, 512, 512]
_ADAMW = OptimizerConfig(_target_="torch.optim.AdamW", weight_decay=0.0)
_ADAM = OptimizerConfig(_target_="torch.optim.Adam", weight_decay=0.0)

holosoma_local_ppo = TrackerPPOAlgoConfig(
    _target_="holosoma_tracker.agents.ppo.TrackerPPO",
    _recursive_=False,
    config=TrackerPPOConfig(
        module_dict=PPOModuleDictConfig(
            actor=ModuleConfig(
                type="HolosomaLocal",
                input_dim=["actor_obs", "actor_targets"],
                output_dim=["robot_action_dim"],
                layer_config=LayerConfig(hidden_dims=_HIDDEN_DIMS, activation="SiLU"),
                min_noise_std=0.001,
            ),
            critic=ModuleConfig(
                type="HolosomaLocalCritic",
                input_dim=["critic_obs", "critic_history"],
                output_dim=[1],
                layer_config=LayerConfig(hidden_dims=_HIDDEN_DIMS, activation="SiLU"),
            ),
        ),
        num_learning_epochs=5,
        num_mini_batches=4,
        num_steps_per_env=24,
        clip_param=0.2,
        gamma=0.99,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.01,
        actor_optimizer=_ADAMW,
        critic_optimizer=_ADAMW,
        actor_learning_rate=2e-5,
        critic_learning_rate=2e-5,
        min_actor_learning_rate=1e-5,
        max_actor_learning_rate=2e-4,
        min_critic_learning_rate=1e-5,
        max_critic_learning_rate=2e-4,
        max_grad_norm=0.1,
        schedule="adaptive",
        desired_kl=0.01,
        use_symmetry=False,
        init_noise_std=0.05,
        empirical_normalization=True,
        init_at_random_ep_len=False,
        num_learning_iterations=40000,
        save_interval=500,
        max_noise_std=0.5,
        frame_order="tracker",
    ),
)

holosoma_local_fast_sac = TrackerFastSACAlgoConfig(
    _target_="holosoma_tracker.agents.fast_sac.TrackerFastSAC",
    _recursive_=False,
    config=TrackerFastSACConfig(
        actor_obs_keys=["actor_obs", "actor_targets"],
        critic_obs_keys=["critic_obs", "critic_history"],
        actor_hidden_dim=1024,
        critic_hidden_dim=3072,
        use_layer_norm=False,
        num_atoms=501,
        v_min=-10.0,
        v_max=10.0,
        gamma=0.99,
        tau=0.005,
        num_steps=3,
        buffer_size=8192,
        batch_size=65536,
        num_updates=4,
        policy_frequency=2,
        actor_learning_rate=1.5e-4,
        critic_learning_rate=1.5e-4,
        alpha_learning_rate=1.5e-4,
        target_entropy_ratio=-0.65,
        compile_mode=None,
        num_learning_iterations=100000,
        lr_schedule_iterations=120000,
        save_interval=5000,
        logging_interval=10,
        sampler_env_steps=24,
    ),
)

holosoma_global_ppo = GlobalPPOAlgoConfig(
    _target_="holosoma_tracker.agents.global_ppo.GlobalPPO",
    _recursive_=False,
    config=GlobalPPOConfig(
        module_dict=PPOModuleDictConfig(
            actor=ModuleConfig(
                type="HolosomaGlobal",
                input_dim=["actor_obs", "actor_targets"],
                output_dim=["robot_action_dim"],
                layer_config=LayerConfig(hidden_dims=[512, 256], activation="SiLU"),
            ),
            critic=ModuleConfig(
                type="HolosomaGlobalCritic",
                input_dim=["critic_obs"],
                output_dim=[1],
                layer_config=LayerConfig(hidden_dims=_HIDDEN_DIMS, activation="SiLU"),
            ),
        ),
        transformer=TransformerConfig(d_model=384, n_heads=6, n_layers=4, mlp_ratio=4, recon_hidden_dims=[512]),
        num_steps_per_env=24,
        num_learning_epochs=5,
        num_mini_batches=4,
        num_learning_iterations=35000,
        save_interval=500,
        clip_param=0.2,
        gamma=0.99,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.013,
        max_grad_norm=0.1,
        init_noise_std=0.05,
        actor_optimizer=_ADAM,
        critic_optimizer=_ADAM,
        actor_learning_rate=2e-5,
        critic_learning_rate=1e-4,
        schedule="adaptive",
        desired_kl=0.01,
        max_actor_learning_rate=2e-4,
        min_actor_learning_rate=1e-5,
        max_critic_learning_rate=1e-4,
        min_critic_learning_rate=1e-4,
        use_symmetry=False,
        init_at_random_ep_len=True,
        empirical_normalization=True,
    ),
)

__all__ = ["holosoma_global_ppo", "holosoma_local_fast_sac", "holosoma_local_ppo"]

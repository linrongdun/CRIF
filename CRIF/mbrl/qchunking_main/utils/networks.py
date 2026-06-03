from typing import Any, Optional, Sequence

import distrax          
import flax.linen as nn 
import jax.numpy as jnp 


def default_init(scale=1.0): 
    """Default kernel initializer."""
    return nn.initializers.variance_scaling(scale, 'fan_avg', 'uniform')


def ensemblize(cls, num_qs, in_axes=None, out_axes=0, **kwargs):
    """Ensemblize a module."""
    return nn.vmap(
        cls,
        variable_axes={'params': 0, 'intermediates': 0},
        split_rngs={'params': True},
        in_axes=in_axes,
        out_axes=out_axes,
        axis_size=num_qs,
        **kwargs,
    )


class FourierFeatures(nn.Module):
    
    output_size: int = 64
    learnable: bool = False

    @nn.compact
    def __call__(self, x: jnp.ndarray):
        if self.learnable:
            w = self.param('kernel', nn.initializers.normal(0.2),
                           (self.output_size // 2, x.shape[-1]), jnp.float32)
            f = 2 * jnp.pi * x @ w.T
        else:
            half_dim = self.output_size // 2
            f = jnp.log(10000) / (half_dim - 1)
            f = jnp.exp(jnp.arange(half_dim) * -f)
            f = x * f
        return jnp.concatenate([jnp.cos(f), jnp.sin(f)], axis=-1)



class Identity(nn.Module):
    """Identity layer."""

    def __call__(self, x):
        return x


class MLP(nn.Module):
    """Multi-layer perceptron.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        activations: Activation function.
        activate_final: Whether to apply activation to the final layer.
        kernel_init: Kernel initializer.
        layer_norm: Whether to apply layer normalization.
    属性超参数：每层多大、激活、是否最后激活、是否 LayerNorm。

    依次建 Dense 层。
    除最后一层外都接激活 + 可选 LayerNorm。
    self.sow(...) 把倒数第二层的特征保存下来，便于后续可视化或辅助 loss。
    返回最后一层输出。
    """

    hidden_dims: Sequence[int]
    activations: Any = nn.gelu
    activate_final: bool = False
    kernel_init: Any = default_init()
    layer_norm: bool = False

    @nn.compact
    def __call__(self, x):
        for i, size in enumerate(self.hidden_dims):
            x = nn.Dense(size, kernel_init=self.kernel_init)(x)
            if i + 1 < len(self.hidden_dims) or self.activate_final:
                x = self.activations(x)
                if self.layer_norm:
                    x = nn.LayerNorm()(x)
            if i == len(self.hidden_dims) - 2:
                self.sow('intermediates', 'feature', x)
        return x


class LogParam(nn.Module):
    """Scalar parameter module with log scale. 可训练标量
    • 创建一个标量参数 log_value，但对外暴露 exp(log_value)。
    • 好处：log 域无约束，但值始终>0，常用于学习方差、温度系数等。
    """

    init_value: float = 1.0

    @nn.compact
    def __call__(self):
        log_value = self.param('log_value', init_fn=lambda key: jnp.full((), jnp.log(self.init_value)))
        return jnp.exp(log_value)


class TransformedWithMode(distrax.Transformed):
    """Transformed distribution with mode calculation.
    TransformedWithMode：带 mode 的分布包装
    """

    def mode(self):
        return self.bijector.forward(self.distribution.mode())


class Actor(nn.Module):
    """Gaussian actor network.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        action_dim: Action dimension.
        layer_norm: Whether to apply layer normalization.
        log_std_min: Minimum value of log standard deviation.
        log_std_max: Maximum value of log standard deviation.
        tanh_squash: Whether to squash the action with tanh.
        state_dependent_std: Whether to use state-dependent standard deviation.
        const_std: Whether to use constant standard deviation.
        final_fc_init_scale: Initial scale of the final fully-connected layer.
        encoder: Optional encoder module to encode the inputs.
    输入：状态 s
    输出：一个高斯分布 N(μ(s), σ(s))，可再加 Tanh 压缩到 [-1, 1]
    支持多种 σ 方案：固定 / 可训练 / 状态相关
    """

    hidden_dims: Sequence[int]
    action_dim: int 
    layer_norm: bool = False 
    log_std_min: Optional[float] = -20 
    log_std_max: Optional[float] = 2 
    tanh_squash: bool = False 
    state_dependent_std: bool = False 
    const_std: bool = True  
    final_fc_init_scale: float = 1e-2 
    encoder: nn.Module = None 

    def setup(self):
        """setup里把子模块拼起来，类似 PyTorch 的 __init__。"""
        
        self.actor_net = MLP(self.hidden_dims, activate_final=True, layer_norm=self.layer_norm)
        
        self.mean_net = nn.Dense(self.action_dim, kernel_init=default_init(self.final_fc_init_scale))  
        if self.state_dependent_std: 
            self.log_std_net = nn.Dense(self.action_dim, kernel_init=default_init(self.final_fc_init_scale)) 
        else:
            if not self.const_std:
                self.log_stds = self.param('log_stds', nn.initializers.zeros, (self.action_dim,)) 

    def __call__(
        self,
        observations,
        temperature=1.0,
    ):
        """Return action distributions.
        • 最后返回一个可采样的分布对象。
        • 调用 dist.sample(seed=key) 就能拿到动作。
        Args:
            observations: Observations.
            temperature: Scaling factor for the standard deviation.
        """
        
        if self.encoder is not None:
            inputs = self.encoder(observations)
        else:
            inputs = observations
        outputs = self.actor_net(inputs)

        means = self.mean_net(outputs) 
        
        if self.state_dependent_std:
            log_stds = self.log_std_net(outputs)
        else:
            if self.const_std:
                log_stds = jnp.zeros_like(means)
            else:
                log_stds = self.log_stds
        
        log_stds = jnp.clip(log_stds, self.log_std_min, self.log_std_max)
        
        distribution = distrax.MultivariateNormalDiag(loc=means, scale_diag=jnp.exp(log_stds) * temperature)
        if self.tanh_squash: 
            distribution = TransformedWithMode(distribution, distrax.Block(distrax.Tanh(), ndims=1))
        return distribution  


class Value(nn.Module):
    """Value/critic network.

    This module can be used for both value V(s, g) and critic Q(s, a, g) functions.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        layer_norm: Whether to apply layer normalization.
        num_ensembles: Number of ensemble components.
        encoder: Optional encoder module to encode the inputs. 可选的编码器模块用于对输入进行编码。

    • 如果 num_ensembles>1，通过 ensemblize 自动复制 MLP，输出多一个维度 [batch, ensembles]。
    • 输入可以是 (s) → V(s)，或 (s,a) → Q(s,a)，靠 actions=None 来控制
    """

    hidden_dims: Sequence[int]
    layer_norm: bool = True 
    num_ensembles: int = 2 
    encoder: nn.Module = None

    def setup(self): 
        mlp_class = MLP
        if self.num_ensembles > 1:
            
            mlp_class = ensemblize(mlp_class, self.num_ensembles)
        
        
        value_net = mlp_class((*self.hidden_dims, 1), activate_final=False, layer_norm=self.layer_norm)

        self.value_net = value_net 

    def __call__(self, observations, actions=None):
        """Return values or critic values.
        输入可以是
        – 只有状态 observations → 输出 V(s)
        – 再加 actions → 输出 Q(s,a)
        Args:
            observations: Observations.
            actions: Actions (optional).
        """
        if self.encoder is not None:
            inputs = [self.encoder(observations)]
        else:
            inputs = [observations]
        if actions is not None: 
            inputs.append(actions)
            
        inputs = jnp.concatenate(inputs, axis=-1)

        v = self.value_net(inputs).squeeze(-1) 

        return v


class ActorVectorField(nn.Module):
    """Actor vector field network for flow matching. 用于流匹配的演员向量场网络。

    Attributes:
        hidden_dims: Hidden layer dimensions.
        action_dim: Action dimension.
        layer_norm: Whether to apply layer normalization.
        encoder: Optional encoder module to encode the inputs.

    • 用于流匹配/扩散策略（Flow Matching）。
    • 输入：状态 s、动作 a、时间 t（可选）
    • 输出：向量场 vθ(s,a,t)，让 ODE 沿着 vθ 从噪声走到真实动作分布。
    • 用 FourierFeatures 把时间 t 先映射到高频向量，再和 s,a 拼起来送进 MLP
    """

    hidden_dims: Sequence[int]
    action_dim: int
    layer_norm: bool = False
    encoder: nn.Module = None
    use_fourier_features: bool = False 
    fourier_feature_dim: int = 64 

    def setup(self) -> None:
        
        self.mlp = MLP((*self.hidden_dims, self.action_dim), activate_final=False, layer_norm=self.layer_norm)
        if self.use_fourier_features:
            self.ff = FourierFeatures(self.fourier_feature_dim) 

    @nn.compact
    def __call__(self, observations, actions, times=None, is_encoded=False):
        """Return the vectors at the given states, actions, and times (optional).

        Args:
            observations: Observations.
            actions: Actions.
            times: Times (optional).
            is_encoded: Whether the observations are already encoded.
        – observations：状态，可以是向量或图像。
        – actions：当前动作。
        – times：可选，时间 t（0~1）。
        – is_encoded：观测是否已经编码过，避免重复编码。
        """
        if not is_encoded and self.encoder is not None:
            observations = self.encoder(observations) 
        if times is None:
            
            inputs = jnp.concatenate([observations, actions], axis=-1)
        else:
            
            if self.use_fourier_features:
                times = self.ff(times)
            inputs = jnp.concatenate([observations, actions, times], axis=-1)
        v = self.mlp(inputs)

        return v

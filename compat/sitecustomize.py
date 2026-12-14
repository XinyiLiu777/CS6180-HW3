"""Allow more FlexAttention graph shapes on V100; apply to every server."""
import torch._dynamo.config as config
config.recompile_limit = 64
config.accumulated_recompile_limit = 4096

import argparse
import json
import math

def model_training_cost_analysis_llama(model_config_path):
    #TODO you code here.
    with open(model_config_path, 'r') as f:
        config = json.load(f)

    batch_size = 1
    hidden_size = config["hidden_size"]  
    num_layers = config["num_hidden_layers"] 
    num_heads = config["num_attention_heads"]  
    head_size = hidden_size // num_heads    # d
    vocab_size = config["vocab_size"]  
    intermediate_size = config["intermediate_size"]  
    seq_length = config["max_sequence_length"] # not sure
    tie_word_embeddings = config["tie_word_embeddings"]
    dtype = config["torch_dtype"]
    if dtype == 'bfloat16' or dtype == "float16":
        byte_size = 2
    elif dtype == 'float32':
        byte_size = 4

    # Calculate total parameters (RoPE will not affect the number of parameters in self-attention)
    embedding_layer_param = 2 * hidden_size * vocab_size if not tie_word_embeddings else hidden_size * vocab_size   # include output layer projection if tie_word_embeddings is False
    self_attention_layer_param = 4 * hidden_size * hidden_size
    feed_forward_layer_param = 3 * hidden_size * intermediate_size
    layer_norm_param = hidden_size

    transformer_layer_param = (self_attention_layer_param + feed_forward_layer_param + (2 * layer_norm_param)) * num_layers
    total_params = embedding_layer_param + transformer_layer_param + layer_norm_param

    # Calculate TFLOPs

    # self-attention
    QKV_projection = 3 * 2 * (batch_size * seq_length * hidden_size * hidden_size)  # Q, K, V projection
    RoPE = 3 * (batch_size * seq_length * num_heads * head_size)  # RoPE
    P = 2 * (batch_size * seq_length * seq_length * num_heads * head_size) + 3 * (batch_size * seq_length * seq_length * num_heads)  # P = Softmax(QK / sqrt(d))
    PV = 2 * (batch_size * seq_length * seq_length * num_heads * head_size)  # PV = P * V
    AWo = 2 * (batch_size * seq_length * hidden_size * hidden_size)  # AWo = Attention Weighted Output
    residual_connection = batch_size * seq_length * hidden_size
    RMS_norm = 4 * (batch_size * seq_length * hidden_size) + 2 * (batch_size * seq_length)

    self_attention_flops = RMS_norm + QKV_projection + RoPE + P + PV + AWo + residual_connection

    # feed-forward SwiGLU
    up_projection = 2 * (batch_size * seq_length * hidden_size * intermediate_size)  
    gate_projection = 2 * (batch_size * seq_length * hidden_size * intermediate_size)
    swish_activation = 4 * batch_size * seq_length * intermediate_size
    element_wise = batch_size * seq_length * intermediate_size
    down_projection = 2 * (batch_size * seq_length * intermediate_size * hidden_size)

    feed_forward_flops = RMS_norm + up_projection + gate_projection + swish_activation + element_wise + down_projection + residual_connection
    flops_layer_TF = (self_attention_flops + feed_forward_flops) / 10**12

    # Calculate peak memory

    # peak memory for attention = Softmax(QK) + V + input for this transformer
    self_attention_memory = (batch_size * num_heads * seq_length * seq_length) + (batch_size * seq_length * num_heads * head_size) + (batch_size * seq_length * hidden_size) 

    # peak memory for feed forward = up projection + gate(SwiGLU) + input for this transformer
    feed_forward_memory = (batch_size * seq_length * intermediate_size) + (batch_size * seq_length * intermediate_size) + (batch_size * seq_length * hidden_size)

    peak_memory_GB = max(self_attention_memory, feed_forward_memory) * byte_size / (1024 ** 3)

    return total_params, flops_layer_TF, peak_memory_GB

def model_training_cost_analysis_deepseek(model_config_path):
    #TODO you code here.
    with open(model_config_path, 'r') as f:
        config = json.load(f)

    batch_size = 1
    seq_length   = config["max_position_embeddings"]
    vocab_size   = config["vocab_size"]            
    hidden_size  = config["hidden_size"]           
    n_layers     = config["num_hidden_layers"]     
    int_size     = config["intermediate_size"]     
    moe_int_size = config["moe_intermediate_size"] 
    n_shared     = config["n_shared_experts"]      # e.g. 1
    n_routed     = config["n_routed_experts"]      # e.g. 256
    # By default, assume every layer is an MoE layer:
    moe_layer_freq = config["moe_layer_freq"]      # e.g. 1 => means "every layer" has MoE

    num_attention_heads = config["num_attention_heads"]
    qk_nope_head_dim = config["qk_nope_head_dim"]
    qk_rope_head_dim = config["qk_rope_head_dim"]
    q_lora_rank  = config.get("q_lora_rank", 0)  
    kv_lora_rank = config.get("kv_lora_rank", 0)
    tie_word_embeddings = config["tie_word_embeddings"]
    activated_experts = config["num_experts_per_tok"]
    dtype = config["torch_dtype"]
    if dtype == 'bfloat16' or dtype == "float16":
        byte_size = 2
    elif dtype == 'float32':
        byte_size = 4
    
    ### Calculate total parameters
    embedding_layer_param = 2 * hidden_size * vocab_size if not tie_word_embeddings else hidden_size * vocab_size

    # self attention params
    intermediate_hidden_dim = num_attention_heads * (qk_rope_head_dim + qk_nope_head_dim)
    KV_down_projection_param = kv_lora_rank * hidden_size
    V_up_projection_param = kv_lora_rank * intermediate_hidden_dim
    K_rope_up_projection_param = kv_lora_rank * qk_rope_head_dim * num_attention_heads
    K_nope_up_projection_param = kv_lora_rank * qk_nope_head_dim * num_attention_heads
    Q_down_projection_param = q_lora_rank * hidden_size
    Q_rope_up_projection_param = q_lora_rank * qk_rope_head_dim * num_attention_heads
    Q_nope_up_projection_param = q_lora_rank * qk_nope_head_dim * num_attention_heads
    self_attention_out_projection_param = hidden_size * intermediate_hidden_dim

    self_attention_params = n_layers * (KV_down_projection_param + V_up_projection_param + K_rope_up_projection_param + K_nope_up_projection_param + Q_down_projection_param + Q_rope_up_projection_param + Q_nope_up_projection_param + self_attention_out_projection_param)

    # feed forward params
    dense_mlp_params_per_layer = 3 * hidden_size * int_size

    experts_per_layer = n_shared + n_routed
    moe_expert_params_per_layer = experts_per_layer * (3 * hidden_size * moe_int_size)
    router_params = hidden_size * experts_per_layer

    MoE_params = n_layers * moe_layer_freq * (moe_expert_params_per_layer + router_params) + n_layers * (1 - moe_layer_freq) * dense_mlp_params_per_layer

    layer_norm_param = hidden_size

    total_params = embedding_layer_param + self_attention_params + MoE_params + layer_norm_param

    
    
    ### Calculate TFLOPs (calculate one layer or all???)

    # self-attention flops
    QKV_projection = (2 * batch_size * hidden_size * seq_length * kv_lora_rank + 
                      2 * batch_size * hidden_size * seq_length * q_lora_rank +
                      2 * batch_size * intermediate_hidden_dim * seq_length * kv_lora_rank +
                      2 * batch_size * num_attention_heads * qk_nope_head_dim * seq_length * kv_lora_rank +
                      2 * batch_size * hidden_size * seq_length * num_attention_heads * qk_nope_head_dim + 
                      2 * batch_size * intermediate_hidden_dim * seq_length * q_lora_rank)
    RoPE = 3 * (batch_size * seq_length * intermediate_hidden_dim)  # 2 RoPE
    P = 2 * (batch_size * seq_length * seq_length * intermediate_hidden_dim) + 3 * (batch_size * seq_length * seq_length * num_attention_heads)  # P = Softmax(QK / sqrt(d))
    PV = 2 * (batch_size * seq_length * seq_length * intermediate_hidden_dim)  # PV = P * V
    AWo = 2 * (batch_size * seq_length * intermediate_hidden_dim * hidden_size)
    residual_connection = batch_size * seq_length * hidden_size
    RMS_norm = 4 * (batch_size * seq_length * hidden_size) + 2 * (batch_size * seq_length)

    self_attention_flops = n_layers * (RMS_norm + QKV_projection + RoPE + P + PV + AWo + residual_connection)

    # moe feed forward flops
    moe_router_projection = 2 * (batch_size * seq_length * activated_experts * hidden_size)
    moe_up_projection = 2 * (batch_size * seq_length * hidden_size * moe_int_size)  
    moe_gate_projection = 2 * (batch_size * seq_length * hidden_size * moe_int_size)
    moe_swish_activation = 4 * batch_size * seq_length * moe_int_size
    moe_element_wise = batch_size * seq_length * moe_int_size
    moe_down_projection = 2 * (batch_size * seq_length * moe_int_size * hidden_size)
    
    MoE_feed_forward_flops = n_layers * moe_layer_freq * (activated_experts + n_shared) * (RMS_norm + moe_router_projection + moe_up_projection + moe_gate_projection + moe_swish_activation + moe_element_wise + moe_down_projection + residual_connection)
    
    # dense feed forward flops
    up_projection = 2 * (batch_size * seq_length * hidden_size * int_size)  
    gate_projection = 2 * (batch_size * seq_length * hidden_size * int_size)
    swish_activation = 4 * batch_size * seq_length * int_size
    element_wise = batch_size * seq_length * int_size
    down_projection = 2 * (batch_size * seq_length * int_size * hidden_size)

    dense_feed_forward_flops = n_layers * (1 - moe_layer_freq) * (RMS_norm + up_projection + gate_projection + swish_activation + element_wise + down_projection + residual_connection)

    flops_layer_TF = ((self_attention_flops + MoE_feed_forward_flops + dense_feed_forward_flops) // n_layers) / 10**12

    
    
    ### Calculate peak memory

    # peak memory for attention: Softmax(QK) + V + input for this transformer
    self_attention_memory = (batch_size * num_attention_heads * seq_length * seq_length) + (batch_size * seq_length * intermediate_hidden_dim) + (batch_size * seq_length * hidden_size)

    # peak memory for feed forward = up projection + gate(SwiGLU) + input for this transformer
    feed_forward_memory = (activated_experts + n_shared) * ((batch_size * seq_length * hidden_size) + (batch_size * seq_length * hidden_size)) + (batch_size * seq_length * hidden_size)
    peak_memory_GB = max(self_attention_memory, feed_forward_memory) * byte_size / (1024 ** 3)

    return total_params, flops_layer_TF, peak_memory_GB

def get_optimal_N_D_from_cost(cost_budget):
    """
    cost_budget:  a monetary training budget (in dollars)
    Returns:
        N: Optimal total model parameters (in absolute numbers)
        D: Optimal number of training tokens (in absolute numbers)
        training_budget_flops: Effective total training FLOPs (in FLOPs)
        best_gpu: name of the selected GPU (one of 'A100', 'V100', 'T4')
    """
    #TODO you code here
    gpus = {
        'A100': {'cost_per_hour': 4.0, 'peak_flops': 312e12},
        'V100': {'cost_per_hour': 2.5, 'peak_flops': 125e12},
        'T4': {'cost_per_hour': 1.0, 'peak_flops': 65e12}
    }
    
    MFU = 0.4
    seconds_per_hour = 3600
    
    best_gpu = None
    max_total_flops = 0
    
    for gpu, specs in gpus.items():
        effective_flops = specs['peak_flops'] * MFU  
        flops_per_hour = effective_flops * seconds_per_hour 
        max_hours = cost_budget / specs['cost_per_hour']  
        total_flops = flops_per_hour * max_hours  

        if total_flops > max_total_flops:
            max_total_flops = total_flops
            best_gpu = gpu
    
    training_budget_flops = max_total_flops
    
    # FLOPs = 6 * N * D and D = 20 * N
    # 120 * N^2 = total_flops
    N = math.sqrt(training_budget_flops / 120)
    D = 20 * N

    # interatively calculate hidden_size and number of layers for LLaMA model
    def generate_llama_config(N, output_path="my_model_config.json"):
        # N ≈ 12 × L × H^2
        estimated_layers = 32
        estimated_hidden_size = int(math.sqrt(N / (12 * 32)))

        while True:
            config = {
                "_name_or_path": "./my_llama_model/",
                "architectures": ["LlamaForCausalLM"],
                "bos_token_id": 1,
                "eos_token_id": 2,
                "hidden_act": "silu",
                "hidden_size": estimated_hidden_size,
                "initializer_range": 0.02,
                "intermediate_size": estimated_hidden_size * 4,
                "max_position_embeddings": 2048,
                "max_sequence_length": 2048,
                "model_type": "llama",
                "num_attention_heads": estimated_hidden_size // 128,
                "num_hidden_layers": estimated_layers,
                "pad_token_id": 0,
                "rms_norm_eps": 1e-6,
                "tie_word_embeddings": False,
                "torch_dtype": "float16",
                "transformers_version": "4.28.0.dev0",
                "use_cache": True,
                "vocab_size": 32000
            }

            with open(output_path, "w") as f:
                json.dump(config, f, indent=4)

            total_params, _, _ = model_training_cost_analysis_llama(output_path)

            if total_params <= N:
                break 
            else:
                if estimated_hidden_size > 512: 
                    estimated_hidden_size -= 1
                else:
                    estimated_layers -= 1
                    estimated_hidden_size = int(math.sqrt(N / (12 * estimated_layers)))

    generate_llama_config(N)

    return N, D, training_budget_flops, best_gpu


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Model training cost analysis')
    parser.add_argument('--model_config', type=str, help='Path to model config file')
    parser.add_argument('--training_budget', type=float, default=None, help='Training budget')
    args = parser.parse_args()

    if args.model_config:
        if 'deepseek' in args.model_config:
            num_parameters, num_flops, memory_cost = model_training_cost_analysis_deepseek(args.model_config)
        elif 'llama' in args.model_config:
            num_parameters, num_flops, memory_cost = model_training_cost_analysis_llama(args.model_config)
        else:
            print('Unknown LLM Type!')
            exit()
        print(f"Number of parameters: {num_parameters}")
        print(f"Number of TFLOPs: {num_flops}")
        print(f"Peak memory cost: {memory_cost} GBs")

    if args.training_budget:    
        N, D, training_budget_flops, best_gpu = get_optimal_N_D_from_cost(args.training_budget)
        print(f"best_gpu: {best_gpu}")
        print(f"training_budget_flops: {training_budget_flops}")
        print(f"Optimal N: {N}")
        print(f"Optimal D: {D}")

    
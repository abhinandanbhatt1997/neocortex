# File: training/dna_encoding.py

def get_best_dna():
    return {
        'num_layers': 6,
        'embedding_dim': 512,
        'num_heads': 8,
        'ffn_hidden_size': 2048,
        'dropout_rate': 0.1,
        'activation_type': 'gelu',
        'attention_type': 'causal',
        'positional_encoding': 'learned',
        'normalization_type': 'layernorm',
        'layerwise_scaling': True,
        'residual_connections': True,
        'parameter_sharing': False,
        'memory_embedding': False
    }

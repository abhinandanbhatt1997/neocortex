# File: training/dna_repair.py

def repair_dna(dna):
    repaired = dna.copy()

    if repaired["embedding_dim"] % repaired["num_heads"] != 0:
        repaired["num_heads"] = max(1, repaired["embedding_dim"] // 64)
        if repaired["embedding_dim"] % repaired["num_heads"] != 0:
            repaired["embedding_dim"] = repaired["num_heads"] * 64

    allowed_activations = ["relu", "gelu", "silu", "tanh"]
    if repaired.get("activation_type") not in allowed_activations:
        repaired["activation_type"] = "gelu"

    allowed_pos_encodings = ["learned", "sinusoidal"]
    if repaired.get("positional_encoding") not in allowed_pos_encodings:
        repaired["positional_encoding"] = "learned"

    allowed_norms = ["layernorm", "rmsnorm"]
    if repaired.get("normalization_type") not in allowed_norms:
        repaired["normalization_type"] = "layernorm"

    for flag in ["layerwise_scaling", "residual_connections", "parameter_sharing", "memory_embedding"]:
        repaired[flag] = bool(repaired.get(flag, False))

    return repaired

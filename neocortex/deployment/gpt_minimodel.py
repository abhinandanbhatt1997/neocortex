# File: deployment/gpt_minimodel.py

import torch
import torch.nn as nn
from training.dna_encoding import get_best_dna
from training.dna_repair import repair_dna
from architecture.gpt_architecture_decoder import NeoCortexDecoder

def load_deployable_model(tokenizer, device="cpu"):
    dna = repair_dna(get_best_dna())
    decoder = NeoCortexDecoder(dna=dna, device=device)
    model = decoder.build_model()
    embedding_dim = dna["embedding_dim"]
    vocab_size = tokenizer.vocab_size

    model["embedding"] = nn.Embedding(vocab_size, embedding_dim).to(device)
    output_layer = nn.Linear(embedding_dim, vocab_size).to(device)

    checkpoint = torch.load("fine_tuned_neocortex.pth", map_location=device)
    model.load_state_dict(checkpoint["model_state"], strict=False)
    output_layer.load_state_dict(checkpoint["output_layer_state"], strict=False)

    model.eval()
    output_layer.eval()
    return model, output_layer

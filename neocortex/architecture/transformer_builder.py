from deployment.gpt_minimodel import GPTMiniModel

def build_transformer_from_dna(dna, vocab_size):
    return GPTMiniModel(
        vocab_size=vocab_size,
        embedding_dim=dna['embedding_dim'],
        num_heads=dna['num_heads'],
        num_layers=dna['num_layers'],
        hidden_dim=dna['hidden_dim'],
        dropout=dna['dropout']
    )
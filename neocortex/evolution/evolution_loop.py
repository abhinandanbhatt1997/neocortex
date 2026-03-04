from training.dna_encoding import get_best_dna
from training.dna_repair import repair_dna
from architecture.transformer_builder import build_transformer_from_dna


def evolve_architecture():
    dna = get_best_dna()
    repaired = repair_dna(dna)
    model = build_transformer_from_dna(repaired, vocab_size=30522)
    print("✅ Evolved and Repaired DNA:", repaired)
    return model
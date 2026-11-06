# Data provenance: all_future_data_compare.xlsx and 000_supplementary_table_2.txt are supplementary materials from the BERT-infect publication.
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extract genomic feature caches for EVHost.

This script builds sequence-level feature dictionaries for past, future,
SARS-CoV-2-related, and influenza datasets. Outputs are pickle files keyed by
sequence ID for downstream training, prediction, and analysis.
"""

import os

from evhost.utils import get_config

CONFIG = get_config()

# Workflow overview:
# 1. Load metadata and family FASTA files.
# 2. Compute codon, dinucleotide, amino-acid, adaptation, and zoonotic feature groups.
# 3. Save ID-aligned feature caches for training and future evaluation.


import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Dict
from collections import Counter
from tqdm import tqdm
from Bio import SeqIO
import math



# Input data, checkpoint, and output paths. Update these entries when using a new dataset.
DATA_PATH = os.path.join(CONFIG["data_root"], "bert_infect_dataset/000_supplementary_table_2.txt")
FASTA_DIR = os.path.join(CONFIG["data_root"], "bert_infect_dataset")


SARS_COV2_FASTA_DIR = os.path.join(CONFIG["data_root"], "bert_infect_dataset/sarbecovirus_future/sarbecovirus")
INFLUENZA_FASTA_DIR = os.path.join(CONFIG["data_root"], "bert_infect_dataset/influenza_virus_future/influenza_virus")

SARS_COV2_META_PATH = os.path.join(CONFIG["data_root"], "bert_infect_dataset/000_supplementary_table_4.txt")
INFLUENZA_META_PATH = os.path.join(CONFIG["data_root"], "bert_infect_dataset/000_supplementary_table_3.txt")


OUTPUT_DIR = os.path.join(CONFIG["data_root"], "features")


# Feature and model dimensions. These values must match the generated caches and checkpoints.
CUB_DIM = 64
DINUC_DIM = 16
CPB_DIM = 256
AA_FREQ_DIM = 20
BRIDGE_DINUC_DIM = 16
ADAPTATION_DIM = 24
ZOONOTIC_DIM = 7


# Training, splitting, and reproducibility settings.
PAST_YEAR_END = 2017
FUTURE_YEAR_START = 2018


HUMAN_CODON_FREQ = {
    'TTT': 17.6, 'TTC': 20.3, 'TTA': 7.7, 'TTG': 12.9,
    'TCT': 15.2, 'TCC': 17.7, 'TCA': 12.2, 'TCG': 4.4,
    'TAT': 12.2, 'TAC': 15.3, 'TAA': 1.0, 'TAG': 0.8,
    'TGT': 10.6, 'TGC': 12.6, 'TGA': 1.6, 'TGG': 13.2,
    'CTT': 13.2, 'CTC': 19.6, 'CTA': 7.2, 'CTG': 39.6,
    'CCT': 17.5, 'CCC': 19.8, 'CCA': 16.9, 'CCG': 6.9,
    'CAT': 10.9, 'CAC': 15.1, 'CAA': 12.3, 'CAG': 34.2,
    'CGT': 4.5, 'CGC': 10.4, 'CGA': 6.2, 'CGG': 11.4,
    'ATT': 16.0, 'ATC': 20.8, 'ATA': 7.5, 'ATG': 22.0,
    'ACT': 13.1, 'ACC': 18.9, 'ACA': 15.1, 'ACG': 6.1,
    'AAT': 17.0, 'AAC': 19.1, 'AAA': 24.4, 'AAG': 31.9,
    'AGT': 12.1, 'AGC': 19.5, 'AGA': 12.2, 'AGG': 12.0,
    'GTT': 11.0, 'GTC': 14.5, 'GTA': 7.1, 'GTG': 28.1,
    'GCT': 18.4, 'GCC': 27.7, 'GCA': 15.8, 'GCG': 7.4,
    'GAT': 21.8, 'GAC': 25.1, 'GAA': 29.0, 'GAG': 39.6,
    'GGT': 10.8, 'GGC': 22.2, 'GGA': 16.5, 'GGG': 16.5,
}

CODON_TO_AA = {
    'TTT': 'F', 'TTC': 'F', 'TTA': 'L', 'TTG': 'L',
    'TCT': 'S', 'TCC': 'S', 'TCA': 'S', 'TCG': 'S',
    'TAT': 'Y', 'TAC': 'Y', 'TAA': '*', 'TAG': '*',
    'TGT': 'C', 'TGC': 'C', 'TGA': '*', 'TGG': 'W',
    'CTT': 'L', 'CTC': 'L', 'CTA': 'L', 'CTG': 'L',
    'CCT': 'P', 'CCC': 'P', 'CCA': 'P', 'CCG': 'P',
    'CAT': 'H', 'CAC': 'H', 'CAA': 'Q', 'CAG': 'Q',
    'CGT': 'R', 'CGC': 'R', 'CGA': 'R', 'CGG': 'R',
    'ATT': 'I', 'ATC': 'I', 'ATA': 'I', 'ATG': 'M',
    'ACT': 'T', 'ACC': 'T', 'ACA': 'T', 'ACG': 'T',
    'AAT': 'N', 'AAC': 'N', 'AAA': 'K', 'AAG': 'K',
    'AGT': 'S', 'AGC': 'S', 'AGA': 'R', 'AGG': 'R',
    'GTT': 'V', 'GTC': 'V', 'GTA': 'V', 'GTG': 'V',
    'GCT': 'A', 'GCC': 'A', 'GCA': 'A', 'GCG': 'A',
    'GAT': 'D', 'GAC': 'D', 'GAA': 'E', 'GAG': 'E',
    'GGT': 'G', 'GGC': 'G', 'GGA': 'G', 'GGG': 'G',
}


# Build human-relative codon adaptiveness weights for CAI.
def get_human_optimal_codons():
    """Build human-relative codon adaptiveness weights for CAI."""
    aa_to_codons = {}
    for codon, aa in CODON_TO_AA.items():
        if aa != '*':
            if aa not in aa_to_codons:
                aa_to_codons[aa] = {}
            aa_to_codons[aa][codon] = HUMAN_CODON_FREQ.get(codon, 0)
    
    w_values = {}
    for aa, codons in aa_to_codons.items():
        max_freq = max(codons.values())
        for codon, freq in codons.items():
            w_values[codon] = freq / max_freq if max_freq > 0 else 0
    
    return w_values


HUMAN_W_VALUES = get_human_optimal_codons()

HUMAN_TRNA_COPY = {
    'TTT': 10, 'TTC': 10, 'TTA': 7, 'TTG': 7,
    'TCT': 11, 'TCC': 11, 'TCA': 11, 'TCG': 4,
    'TAT': 15, 'TAC': 15, 'TGT': 30, 'TGC': 30, 'TGG': 8,
    'CTT': 12, 'CTC': 12, 'CTA': 4, 'CTG': 12,
    'CCT': 10, 'CCC': 10, 'CCA': 10, 'CCG': 6,
    'CAT': 11, 'CAC': 11, 'CAA': 11, 'CAG': 11,
    'CGT': 5, 'CGC': 5, 'CGA': 5, 'CGG': 5,
    'ATT': 16, 'ATC': 16, 'ATA': 5, 'ATG': 20,
    'ACT': 11, 'ACC': 11, 'ACA': 11, 'ACG': 6,
    'AAT': 24, 'AAC': 24, 'AAA': 16, 'AAG': 16,
    'AGT': 11, 'AGC': 11, 'AGA': 11, 'AGG': 11,
    'GTT': 11, 'GTC': 11, 'GTA': 5, 'GTG': 11,
    'GCT': 28, 'GCC': 28, 'GCA': 28, 'GCG': 6,
    'GAT': 19, 'GAC': 19, 'GAA': 14, 'GAG': 14,
    'GGT': 10, 'GGC': 10, 'GGA': 10, 'GGG': 10,
}


print("Loading script... Feature extraction functions will be defined next.")




# Normalize RNA/DNA input and keep canonical DNA bases only.
def clean_sequence(sequence: str) -> str:
    """Normalize RNA/DNA input and keep canonical DNA bases only."""
    sequence = sequence.upper().replace('U', 'T')
    return ''.join(c if c in 'ACGT' else '' for c in sequence)


# Compute Codon Adaptation Index using human codon adaptiveness weights.
def compute_cai(sequence: str) -> float:
    """Compute Codon Adaptation Index using human codon adaptiveness weights."""
    sequence = clean_sequence(sequence)
    codons = [sequence[i:i+3] for i in range(0, len(sequence)-2, 3) if len(sequence[i:i+3]) == 3]
    if len(codons) == 0:
        return 0.0
    stop_codons = {'TAA', 'TAG', 'TGA'}
    valid_codons = [c for c in codons if c not in stop_codons and c in HUMAN_W_VALUES]
    if len(valid_codons) == 0:
        return 0.0
    log_sum = sum(math.log(HUMAN_W_VALUES[c] + 1e-10) for c in valid_codons)
    return math.exp(log_sum / len(valid_codons))


# Compute the CpG observed-over-expected ratio.
def compute_cpg_oe(sequence: str) -> float:
    """Compute the CpG observed-over-expected ratio."""
    sequence = clean_sequence(sequence)
    if len(sequence) < 2:
        return 0.0
    cpg_count = sequence.count('CG')
    c_count = sequence.count('C')
    g_count = sequence.count('G')
    if c_count == 0 or g_count == 0:
        return 0.0
    expected = (c_count * g_count) / len(sequence)
    return cpg_count / expected if expected > 0 else 0.0


# Compute the UpA observed-over-expected ratio.
def compute_upa_oe(sequence: str) -> float:
    """Compute the UpA observed-over-expected ratio."""
    sequence = clean_sequence(sequence)
    if len(sequence) < 2:
        return 0.0
    upa_count = sequence.count('TA')
    t_count = sequence.count('T')
    a_count = sequence.count('A')
    if t_count == 0 or a_count == 0:
        return 0.0
    expected = (t_count * a_count) / len(sequence)
    return upa_count / expected if expected > 0 else 0.0


# Compute observed-over-expected ratios for all 16 dinucleotides.
def compute_dinuc_oe(sequence: str) -> np.ndarray:
    """Compute observed-over-expected ratios for all 16 dinucleotides."""
    sequence = clean_sequence(sequence)
    if len(sequence) < 2:
        return np.zeros(16, dtype=np.float32)
    
    nuc_counts = Counter(sequence)
    total = len(sequence)
    nuc_freq = {n: nuc_counts.get(n, 0) / total for n in 'ACGT'}
    
    dinucs = [sequence[i:i+2] for i in range(len(sequence)-1)]
    dinuc_counts = Counter(dinucs)
    total_dinucs = len(dinucs)
    
    all_dinucs = [a+b for a in 'ACGT' for b in 'ACGT']
    oe_values = []
    for dinuc in all_dinucs:
        observed = dinuc_counts.get(dinuc, 0) / total_dinucs if total_dinucs > 0 else 0
        expected = nuc_freq.get(dinuc[0], 0) * nuc_freq.get(dinuc[1], 0)
        oe_values.append(observed / expected if expected > 1e-10 else 0.0)
    
    return np.array(oe_values, dtype=np.float32)


# Compute GC content at third codon positions.
def compute_gc3(sequence: str) -> float:
    """Compute GC content at third codon positions."""
    sequence = clean_sequence(sequence)
    codons = [sequence[i:i+3] for i in range(0, len(sequence)-2, 3) if len(sequence[i:i+3]) == 3]
    if len(codons) == 0:
        return 0.0
    gc3_count = sum(1 for c in codons if c[2] in 'GC')
    return gc3_count / len(codons)


# Estimate effective number of codons from synonymous codon usage.
def compute_enc(sequence: str) -> float:
    """Estimate effective number of codons from synonymous codon usage."""
    sequence = clean_sequence(sequence)
    codons = [sequence[i:i+3] for i in range(0, len(sequence)-2, 3) if len(sequence[i:i+3]) == 3]
    if len(codons) < 10:
        return 61.0
    
    aa_to_codons_used = {}
    for codon in codons:
        aa = CODON_TO_AA.get(codon, 'X')
        if aa not in '*X':
            if aa not in aa_to_codons_used:
                aa_to_codons_used[aa] = []
            aa_to_codons_used[aa].append(codon)
    
    family_sizes = {1: [], 2: [], 3: [], 4: [], 6: []}
    aa_family_size = {
        'M': 1, 'W': 1, 'F': 2, 'Y': 2, 'H': 2, 'Q': 2, 'N': 2, 'K': 2, 'D': 2, 'E': 2, 'C': 2,
        'I': 3, 'V': 4, 'P': 4, 'T': 4, 'A': 4, 'G': 4, 'L': 6, 'R': 6, 'S': 6,
    }
    
    for aa, used_codons in aa_to_codons_used.items():
        n = len(used_codons)
        if n < 2:
            continue
        codon_counts = Counter(used_codons)
        p_values = [count / n for count in codon_counts.values()]
        f_value = (n * sum(p**2 for p in p_values) - 1) / (n - 1)
        family_size = aa_family_size.get(aa, 4)
        if family_size in family_sizes:
            family_sizes[family_size].append(f_value)
    
    f_means = {size: np.mean(f_values) for size, f_values in family_sizes.items() if f_values}
    
    enc = 2 if (1 in f_means or len(family_sizes[1]) > 0) else 0
    enc += 9 / f_means[2] if 2 in f_means else (9 if len(family_sizes[2]) == 0 else 0)
    enc += 1 / f_means[3] if 3 in f_means else (1 if len(family_sizes[3]) == 0 else 0)
    enc += 5 / f_means[4] if 4 in f_means else (5 if len(family_sizes[4]) == 0 else 0)
    enc += 3 / f_means[6] if 6 in f_means else (3 if len(family_sizes[6]) == 0 else 0)
    
    return max(20, min(61, enc))


# Approximate tRNA adaptation index from human tRNA copy numbers.
def compute_tai(sequence: str) -> float:
    """Approximate tRNA adaptation index from human tRNA copy numbers."""
    sequence = clean_sequence(sequence)
    codons = [sequence[i:i+3] for i in range(0, len(sequence)-2, 3) if len(sequence[i:i+3]) == 3]
    if len(codons) == 0:
        return 0.0
    stop_codons = {'TAA', 'TAG', 'TGA'}
    valid_codons = [c for c in codons if c not in stop_codons and c in HUMAN_TRNA_COPY]
    if len(valid_codons) == 0:
        return 0.0
    max_copy = max(HUMAN_TRNA_COPY.values())
    w_values = {c: copy / max_copy for c, copy in HUMAN_TRNA_COPY.items()}
    log_sum = sum(math.log(w_values.get(c, 0.01) + 1e-10) for c in valid_codons)
    return math.exp(log_sum / len(valid_codons))


# Compute overall GC fraction for the sequence.
def compute_gc_content(sequence: str) -> float:
    """Compute overall GC fraction for the sequence."""
    sequence = clean_sequence(sequence)
    if len(sequence) == 0:
        return 0.0
    return (sequence.count('G') + sequence.count('C')) / len(sequence)


# Compute the CpG-to-GpC ratio.
def compute_cpg_ratio(sequence: str) -> float:
    """Compute the CpG-to-GpC ratio."""
    sequence = clean_sequence(sequence)
    if len(sequence) < 2:
        return 0.0
    cpg_count = sequence.count('CG')
    gpc_count = sequence.count('GC')
    return cpg_count / gpc_count if gpc_count > 0 else 0.0


# Estimate normalized nucleotide entropy as sequence complexity.
def compute_sequence_complexity(sequence: str) -> float:
    """Estimate normalized nucleotide entropy as sequence complexity."""
    sequence = clean_sequence(sequence)
    if len(sequence) < 10:
        return 0.0
    k = 3
    kmers = [sequence[i:i+k] for i in range(len(sequence)-k+1)]
    unique_kmers = len(set(kmers))
    max_possible = min(len(kmers), 4**k)
    return unique_kmers / max_possible if max_possible > 0 else 0.0


# Measure synonymous codon diversity across amino acids.
def compute_codon_flexibility(sequence: str) -> float:
    """Measure synonymous codon diversity across amino acids."""
    sequence = clean_sequence(sequence)
    codons = [sequence[i:i+3] for i in range(0, len(sequence)-2, 3) if len(sequence[i:i+3]) == 3]
    if len(codons) < 10:
        return 0.0
    
    aa_to_codons_used = {}
    for codon in codons:
        aa = CODON_TO_AA.get(codon, 'X')
        if aa not in '*X':
            if aa not in aa_to_codons_used:
                aa_to_codons_used[aa] = set()
            aa_to_codons_used[aa].add(codon)
    
    aa_family_size = {
        'M': 1, 'W': 1, 'F': 2, 'Y': 2, 'H': 2, 'Q': 2, 'N': 2, 'K': 2, 'D': 2, 'E': 2, 'C': 2,
        'I': 3, 'V': 4, 'P': 4, 'T': 4, 'A': 4, 'G': 4, 'L': 6, 'R': 6, 'S': 6,
    }
    
    flexibility_scores = []
    for aa, used_codons in aa_to_codons_used.items():
        family_size = aa_family_size.get(aa, 1)
        if family_size > 1:
            flexibility_scores.append(len(used_codons) / family_size)
    
    return np.mean(flexibility_scores) if flexibility_scores else 0.0


# Measure distance from human codon-usage frequencies.
def compute_human_codon_distance(sequence: str) -> float:
    """Measure distance from human codon-usage frequencies."""
    sequence = clean_sequence(sequence)
    codons = [sequence[i:i+3] for i in range(0, len(sequence)-2, 3) if len(sequence[i:i+3]) == 3]
    if len(codons) == 0:
        return 1.0
    
    codon_counts = Counter(codons)
    total = sum(codon_counts.values())
    virus_freq = {c: codon_counts.get(c, 0) / total for c in HUMAN_CODON_FREQ.keys()}
    
    human_total = sum(HUMAN_CODON_FREQ.values())
    human_freq = {c: f / human_total for c, f in HUMAN_CODON_FREQ.items()}
    
    distance = 0
    for codon in HUMAN_CODON_FREQ.keys():
        distance += (virus_freq.get(codon, 0) - human_freq.get(codon, 0)) ** 2
    
    return math.sqrt(distance)


# Compute strand GC skew.
def compute_gc_skew(sequence: str) -> float:
    """Compute strand GC skew."""
    sequence = clean_sequence(sequence)
    g_count = sequence.count('G')
    c_count = sequence.count('C')
    total = g_count + c_count
    return (g_count - c_count) / total if total > 0 else 0.0


# Compute strand AT skew.
def compute_at_skew(sequence: str) -> float:
    """Compute strand AT skew."""
    sequence = clean_sequence(sequence)
    a_count = sequence.count('A')
    t_count = sequence.count('T')
    total = a_count + t_count
    return (a_count - t_count) / total if total > 0 else 0.0


print("Feature extraction functions loaded.")


# Build host-adaptation features such as CAI, GC, skew, and codon bias metrics.
def extract_adaptation_features(sequence: str) -> np.ndarray:
    """Build host-adaptation features such as CAI, GC, skew, and codon bias metrics."""
    features = [
        compute_cai(sequence),
        compute_cpg_oe(sequence),
        compute_upa_oe(sequence),
    ]
    features.extend(compute_dinuc_oe(sequence))
    features.extend([
        compute_gc3(sequence),
        (compute_enc(sequence) - 20) / 41,
        compute_tai(sequence),
        compute_gc_content(sequence),
        compute_cpg_ratio(sequence),
    ])
    return np.array(features, dtype=np.float32)


# Build heuristic zoonotic-potential features from dinucleotide and codon-usage signals.
def extract_zoonotic_features(sequence: str) -> np.ndarray:
    """Build heuristic zoonotic-potential features from dinucleotide and codon-usage signals."""
    features = [
        compute_sequence_complexity(sequence),
        compute_codon_flexibility(sequence),
        compute_human_codon_distance(sequence),
        max(0, 1 - compute_cpg_oe(sequence)),  # CpG suppression
        max(0, 1 - compute_upa_oe(sequence)),  # UpA suppression
        compute_gc_skew(sequence),
        compute_at_skew(sequence),
    ]
    return np.array(features, dtype=np.float32)


# Return a normalized 64-codon usage vector.
def compute_codon_usage(sequence: str) -> np.ndarray:
    """Return a normalized 64-codon usage vector."""
    sequence = clean_sequence(sequence)
    codons = [sequence[i:i+3] for i in range(0, len(sequence)-2, 3) if len(sequence[i:i+3]) == 3]
    if len(codons) == 0:
        return np.zeros(64, dtype=np.float32)
    codon_counts = Counter(codons)
    total = sum(codon_counts.values())
    all_codons = [a+b+c for a in 'ACGT' for b in 'ACGT' for c in 'ACGT']
    return np.array([codon_counts.get(c, 0) / total for c in all_codons], dtype=np.float32)


# Return a normalized 16-dinucleotide frequency vector.
def compute_dinucleotide_freq(sequence: str) -> np.ndarray:
    """Return a normalized 16-dinucleotide frequency vector."""
    sequence = clean_sequence(sequence)
    if len(sequence) < 2:
        return np.zeros(16, dtype=np.float32)
    dinucs = [sequence[i:i+2] for i in range(len(sequence)-1)]
    dinuc_counts = Counter(dinucs)
    total = sum(dinuc_counts.values())
    all_dinucs = [a+b for a in 'ACGT' for b in 'ACGT']
    return np.array([dinuc_counts.get(d, 0) / total for d in all_dinucs], dtype=np.float32)


# Return a 256-dimensional codon-pair bias vector.
def compute_codon_pair_bias(sequence: str) -> np.ndarray:
    """Return a 256-dimensional codon-pair bias vector."""
    sequence = clean_sequence(sequence)
    codons = [sequence[i:i+3] for i in range(0, len(sequence)-2, 3) if len(sequence[i:i+3]) == 3]
    if len(codons) < 2:
        return np.zeros(CPB_DIM, dtype=np.float32)
    
    stop_codons = {'TAA', 'TAG', 'TGA'}
    all_codons = [a+b+c for a in 'ACGT' for b in 'ACGT' for c in 'ACGT']
    sense_codons = [c for c in all_codons if c not in stop_codons]
    
    codon_counts = Counter(codons)
    total_codons = sum(codon_counts.values())
    codon_freq = {c: codon_counts.get(c, 0) / total_codons for c in sense_codons}
    
    codon_pairs = [(codons[i], codons[i+1]) for i in range(len(codons)-1)]
    pair_counts = Counter(codon_pairs)
    total_pairs = sum(pair_counts.values())
    
    cps_scores = {}
    for (c1, c2), count in pair_counts.items():
        if c1 in stop_codons or c2 in stop_codons:
            continue
        observed = count / total_pairs
        expected = codon_freq.get(c1, 1e-8) * codon_freq.get(c2, 1e-8)
        if expected > 1e-8:
            cps_scores[(c1, c2)] = np.log((observed + 1e-8) / expected)
    
    selected_pairs = [(c1, c2) for c1 in sense_codons for c2 in sense_codons][:CPB_DIM]
    return np.array([cps_scores.get(pair, 0.0) for pair in selected_pairs], dtype=np.float32)


# Return a normalized 20-amino-acid frequency vector.
def compute_amino_acid_freq(sequence: str) -> np.ndarray:
    """Return a normalized 20-amino-acid frequency vector."""
    amino_acids = 'ACDEFGHIKLMNPQRSTVWY'
    sequence = clean_sequence(sequence)
    codons = [sequence[i:i+3] for i in range(0, len(sequence)-2, 3) if len(sequence[i:i+3]) == 3]
    if len(codons) == 0:
        return np.zeros(AA_FREQ_DIM, dtype=np.float32)
    aa_counts = Counter(CODON_TO_AA.get(c, 'X') for c in codons if CODON_TO_AA.get(c, 'X') not in '*X')
    total = sum(aa_counts.values())
    if total == 0:
        return np.zeros(AA_FREQ_DIM, dtype=np.float32)
    return np.array([aa_counts.get(aa, 0) / total for aa in amino_acids], dtype=np.float32)


# Count dinucleotides spanning adjacent codon boundaries.
def compute_bridge_dinucleotide_bias(sequence: str) -> np.ndarray:
    """Count dinucleotides spanning adjacent codon boundaries."""
    sequence = clean_sequence(sequence)
    codons = [sequence[i:i+3] for i in range(0, len(sequence)-2, 3) if len(sequence[i:i+3]) == 3]
    if len(codons) < 2:
        return np.zeros(BRIDGE_DINUC_DIM, dtype=np.float32)
    bridge_dinucs = [codons[i][2] + codons[i+1][0] for i in range(len(codons) - 1)]
    dinuc_counts = Counter(bridge_dinucs)
    total = sum(dinuc_counts.values())
    all_dinucs = [a+b for a in 'ACGT' for b in 'ACGT']
    return np.array([dinuc_counts.get(d, 0) / total for d in all_dinucs], dtype=np.float32)


# Compute every genomic feature group for one sequence.
def extract_all_features(sequence: str) -> Dict[str, np.ndarray]:
    """Compute every genomic feature group for one sequence."""
    return {
        'cub': compute_codon_usage(sequence),
        'dinuc': compute_dinucleotide_freq(sequence),
        'cpb': compute_codon_pair_bias(sequence),
        'aa_freq': compute_amino_acid_freq(sequence),
        'bridge_dinuc': compute_bridge_dinucleotide_bias(sequence),
        'adaptation': extract_adaptation_features(sequence),
        'zoonotic': extract_zoonotic_features(sequence),
    }


print("All feature extraction functions ready.")




# Load metadata and derive sequence labels and collection years.
def load_metadata() -> pd.DataFrame:
    """Load metadata and derive sequence labels and collection years."""
    print(f"\n[DATA] Loading metadata from: {DATA_PATH}")
    
    df = pd.read_csv(DATA_PATH, sep='\t', skiprows=4, encoding='latin-1', low_memory=False)
    df['Species'] = df['Species'].astype(str).str.strip()
    df['Host'] = df['Host'].astype(str).str.strip()
    

    # df = df[df['Species'] != 'Unknown'].copy()
    

    # if 'dataset' in df.columns:
    #     df = df[df['dataset'] == 'past'].copy()
    

    if 'collection_year' in df.columns:
        print("  Using 'collection_year' column")
        df['year'] = pd.to_numeric(df['collection_year'], errors='coerce')
    else:
        print("  Parsing year from 'Collection_Date' column")
        def extract_year(date_str):
            try:
                if pd.isna(date_str):
                    return None
                date_str = str(date_str)
                if '-' in date_str:
                    parts = date_str.split('-')
                    for part in parts:
                        if part.isdigit():
                            if len(part) == 4:
                                return int(part)
                            elif len(part) == 2:
                                year = int(part)
                                return 2000 + year if year < 50 else 1900 + year
                    return int(parts[0]) if parts[0].isdigit() else None
                elif '/' in date_str:
                    parts = date_str.split('/')
                    year = int(parts[-1]) if len(parts[-1]) == 4 else int(parts[0])
                    return year
                elif len(date_str) == 4 and date_str.isdigit():
                    return int(date_str)
            except:
                return None
            return None
        df['year'] = df['Collection_Date'].apply(extract_year)
    
    print(f"  Total records: {len(df)}")
    print(f"  Valid years: {df['year'].notna().sum()}")
    print(f"  Year range: {df['year'].min()} - {df['year'].max()}")
    
    return df


# Find family-level past FASTA files used for pre-2018 training data.
def find_past_fasta_files(base_dir: str) -> List[str]:
    """Find family-level past FASTA files used for pre-2018 training data."""
    EXCLUDE_FOLDERS = {"000_phylogentic_tree"}
    FUTURE_ONLY_FOLDERS = {"influenza_virus_future", "sarbecovirus_future"}
    
    fasta_files = []
    data_path = Path(base_dir)
    folders = sorted([f for f in data_path.iterdir() if f.is_dir() and f.name not in EXCLUDE_FOLDERS])
    
    for folder in folders:
        if folder.name in FUTURE_ONLY_FOLDERS:
            continue
        past_file = folder / "past.fasta"
        if past_file.exists():
            fasta_files.append(str(past_file))
    
    print(f"  Found {len(fasta_files)} past.fasta files")
    return fasta_files


# Find family-level future FASTA files while excluding special evaluation sets.
def find_future_fasta_files(base_dir: str) -> List[str]:
    """Find family-level future FASTA files while excluding special evaluation sets."""
    EXCLUDE_FOLDERS = {"000_phylogentic_tree", "influenza_virus_future", "sarbecovirus_future"}
    
    fasta_files = []
    data_path = Path(base_dir)
    folders = sorted([f for f in data_path.iterdir() if f.is_dir() and f.name not in EXCLUDE_FOLDERS])
    
    for folder in folders:
        future_file = folder / "future.fasta"
        if future_file.exists():
            fasta_files.append(str(future_file))
    
    print(f"  Found {len(fasta_files)} future.fasta files")
    return fasta_files


# Load FASTA sequences and align them with metadata-derived IDs and years.
def load_sequences_from_fasta_files(fasta_files: List[str], df: pd.DataFrame, 
                                     min_length: int = 100) -> Tuple[List[str], List[str], List[int]]:
    """Load FASTA sequences and align them with metadata-derived IDs and years."""
    id_col = df.columns[0]
    id_to_year = dict(zip(df[id_col].astype(str), df['year']))
    
    sequences, ids, years = [], [], []
    
    for fasta_file in tqdm(fasta_files, desc="Loading FASTA"):
        try:
            for record in SeqIO.parse(fasta_file, "fasta"):
                seq_id = record.id
                year = id_to_year.get(seq_id) or id_to_year.get(seq_id.split('.')[0])
                
                if year is None or pd.isna(year):
                    continue
                
                sequence = str(record.seq).upper().replace("U", "T")
                if len(sequence) >= min_length:
                    sequences.append(sequence)
                    ids.append(seq_id)
                    years.append(int(year))
        except Exception as e:
            print(f"  Warning: {fasta_file}: {e}")
    
    return sequences, ids, years


# Load special SARS-CoV-2-related or influenza evaluation sequences.
def load_sars_or_influenza(fasta_dir: str, meta_path: str, 
                           dataset_name: str) -> Tuple[List[str], List[str]]:
    """Load special SARS-CoV-2-related or influenza evaluation sequences."""
    print(f"\n[{dataset_name}] Loading data...")
    

    fasta_path = Path(fasta_dir)
    fasta_files = list(fasta_path.glob("*.fasta")) + list(fasta_path.glob("*.fa"))
    
    if not fasta_files:

        future_file = fasta_path / "future.fasta"
        if future_file.exists():
            fasta_files = [future_file]
        else:
            print(f"  [ERROR] No FASTA files found in: {fasta_dir}")
            return [], []
    
    print(f"  Using FASTA: {fasta_files[0]}")
    

    if not os.path.exists(meta_path):
        print(f"  [WARNING] Metadata not found: {meta_path}")

        sequences, ids = [], []
        for record in SeqIO.parse(str(fasta_files[0]), "fasta"):
            seq = str(record.seq).upper().replace("U", "T")
            if len(seq) >= 100:
                sequences.append(seq)
                ids.append(record.id)
        return sequences, ids
    
    df = pd.read_csv(meta_path, sep='\t', skiprows=4, encoding='latin-1', low_memory=False)
    

    if 'Accession' in df.columns:
        df = df.rename(columns={'Accession': 'ID'})
    
    id_col = 'ID' if 'ID' in df.columns else df.columns[0]
    valid_ids = set(df[id_col].astype(str).tolist())
    

    sequences, ids = [], []
    fasta_ids_found = set()
    for record in SeqIO.parse(str(fasta_files[0]), "fasta"):
        seq_id = record.id
        fasta_ids_found.add(seq_id)
        if seq_id in valid_ids or seq_id.split('.')[0] in valid_ids:
            seq = str(record.seq).upper().replace("U", "T")
            if len(seq) >= 100:
                sequences.append(seq)
                ids.append(seq_id)
    
    print(f"  Loaded {len(sequences)} sequences")
    print(f"  FASTA contains {len(fasta_ids_found)} total sequences")
    print(f"  Metadata contains {len(valid_ids)} IDs")
    print(f"  Matched: {len(sequences)}/{len(valid_ids)} ({len(sequences)/len(valid_ids)*100:.1f}%)")
    

    if len(sequences) < len(valid_ids):
        print(f"  [INFO] {len(valid_ids) - len(sequences)} sequences from metadata not found in FASTA")
        print(f"  [INFO] This is normal - FASTA may not contain all sequences from metadata")
    
    return sequences, ids


print("Data loading functions ready.")




# Extract all genomic feature groups for a batch of sequences.
def extract_features_batch(sequences: List[str], ids: List[str]) -> Dict[str, np.ndarray]:
    """Extract all genomic feature groups for a batch of sequences."""
    n_samples = len(sequences)
    

    features_dict = {
        'cub': np.zeros((n_samples, CUB_DIM), dtype=np.float32),
        'dinuc': np.zeros((n_samples, DINUC_DIM), dtype=np.float32),
        'cpb': np.zeros((n_samples, CPB_DIM), dtype=np.float32),
        'aa_freq': np.zeros((n_samples, AA_FREQ_DIM), dtype=np.float32),
        'bridge_dinuc': np.zeros((n_samples, BRIDGE_DINUC_DIM), dtype=np.float32),
        'adaptation': np.zeros((n_samples, ADAPTATION_DIM), dtype=np.float32),
        'zoonotic': np.zeros((n_samples, ZOONOTIC_DIM), dtype=np.float32),
        'ids': ids,
    }
    

    for i, seq in enumerate(tqdm(sequences, desc="Extracting features")):
        try:
            feats = extract_all_features(seq)
            features_dict['cub'][i] = feats['cub']
            features_dict['dinuc'][i] = feats['dinuc']
            features_dict['cpb'][i] = feats['cpb']
            features_dict['aa_freq'][i] = feats['aa_freq']
            features_dict['bridge_dinuc'][i] = feats['bridge_dinuc']
            features_dict['adaptation'][i] = feats['adaptation']
            features_dict['zoonotic'][i] = feats['zoonotic']
        except Exception as e:
            print(f"  Warning: Failed to extract features for {ids[i]}: {e}")

    
    return features_dict


# Persist feature arrays and sequence IDs as an ID-keyed pickle cache.
def save_features(features_dict: Dict, output_path: str, dataset_name: str):
    """Persist feature arrays and sequence IDs as an ID-keyed pickle cache."""
    print(f"\n[SAVE] Saving {dataset_name} features to: {output_path}")
    

    print(f"  Feature dimensions:")
    for key, value in features_dict.items():
        if key != 'ids':
            print(f"    {key}: {value.shape}")
        else:
            print(f"    {key}: {len(value)} IDs")
    

    with open(output_path, 'wb') as f:
        pickle.dump(features_dict, f)
    
    print(f"  [OK] Saved successfully")


# Build the past feature cache for sequences before the future cutoff year.
def extract_past_features():
    """Build the past feature cache for sequences before the future cutoff year."""
    print("\n" + "="*60)
    print("Extracting PAST features (year < 2018)")
    print("="*60)

    output_path = os.path.join(OUTPUT_DIR, "past_features_with_ids.pkl")


    if os.path.exists(output_path):
        print(f"\n  [CACHE] Found existing cache: {output_path}")
        try:
            with open(output_path, 'rb') as f:
                cached_features = pickle.load(f)
            cached_count = len(cached_features.get('ids', []))
            print(f"  [CACHE] Cached features contain {cached_count} samples")
            print(f"  [CACHE] Using cached features (delete cache file to re-extract)")
            return cached_features
        except Exception as e:
            print(f"  [WARNING] Failed to load cache: {e}")
            print(f"  [INFO] Will re-extract features")


    df = load_metadata()


    past_df = df[df['year'] < FUTURE_YEAR_START].copy()
    print(f"\n  Past samples (year < {FUTURE_YEAR_START}): {len(past_df)}")


    fasta_files = find_past_fasta_files(FASTA_DIR)


    sequences, ids, years = load_sequences_from_fasta_files(fasta_files, past_df)
    print(f"\n  Loaded {len(sequences)} past sequences")


    features_dict = extract_features_batch(sequences, ids)


    save_features(features_dict, output_path, "PAST")

    return features_dict


# Build the future feature cache for sequences at or after the cutoff year.
def extract_future_features():
    """Build the future feature cache for sequences at or after the cutoff year."""
    print("\n" + "="*60)
    print("Extracting FUTURE features (year >= 2018, excluding SARS & Influenza)")
    print("="*60)

    output_path = os.path.join(OUTPUT_DIR, "future_features_with_ids.pkl")


    if os.path.exists(output_path):
        print(f"\n  [CACHE] Found existing cache: {output_path}")
        try:
            with open(output_path, 'rb') as f:
                cached_features = pickle.load(f)
            cached_count = len(cached_features.get('ids', []))
            print(f"  [CACHE] Cached features contain {cached_count} samples")
            print(f"  [CACHE] Using cached features (delete cache file to re-extract)")
            return cached_features
        except Exception as e:
            print(f"  [WARNING] Failed to load cache: {e}")
            print(f"  [INFO] Will re-extract features")


    df = load_metadata()


    future_df = df[df['year'] >= FUTURE_YEAR_START].copy()
    print(f"\n  Future samples (year >= {FUTURE_YEAR_START}): {len(future_df)}")


    fasta_files = find_future_fasta_files(FASTA_DIR)


    sequences, ids, years = load_sequences_from_fasta_files(fasta_files, future_df)
    print(f"\n  Loaded {len(sequences)} future sequences")


    features_dict = extract_features_batch(sequences, ids)


    save_features(features_dict, output_path, "FUTURE")

    return features_dict


# Build the SARS-CoV-2-related feature cache.
def extract_sars_features():
    """Build the SARS-CoV-2-related feature cache."""
    print("\n" + "="*60)
    print("Extracting SARS-CoV-2 features")
    print("="*60)

    output_path = os.path.join(OUTPUT_DIR, "sars_features_with_ids.pkl")


    if os.path.exists(output_path):
        print(f"\n  [CACHE] Found existing cache: {output_path}")
        try:
            with open(output_path, 'rb') as f:
                cached_features = pickle.load(f)
            cached_count = len(cached_features.get('ids', []))
            print(f"  [CACHE] Cached features contain {cached_count} samples")


            fasta_path = Path(SARS_COV2_FASTA_DIR)
            fasta_files = list(fasta_path.glob("*.fasta")) + list(fasta_path.glob("*.fa"))
            if not fasta_files:
                future_file = fasta_path / "future.fasta"
                if future_file.exists():
                    fasta_files = [future_file]

            if fasta_files:
                fasta_count = sum(1 for _ in SeqIO.parse(str(fasta_files[0]), "fasta"))
                print(f"  [CACHE] FASTA contains {fasta_count} sequences")

                if cached_count == fasta_count:
                    print(f"  [CACHE] ✓ Cache matches FASTA (both have {cached_count} sequences)")
                    print(f"  [CACHE] Using cached features (delete cache file to re-extract)")
                    return cached_features
                else:
                    print(f"  [CACHE] ✗ Cache mismatch: cached={cached_count}, FASTA={fasta_count}")
                    print(f"  [INFO] Will re-extract features")
            else:
                print(f"  [CACHE] Using cached features (delete cache file to re-extract)")
                return cached_features
        except Exception as e:
            print(f"  [WARNING] Failed to load cache: {e}")
            print(f"  [INFO] Will re-extract features")


    sequences, ids = load_sars_or_influenza(
        SARS_COV2_FASTA_DIR,
        SARS_COV2_META_PATH,
        "SARS-CoV-2"
    )

    if len(sequences) == 0:
        print("  [ERROR] No sequences loaded")
        return None


    features_dict = extract_features_batch(sequences, ids)


    save_features(features_dict, output_path, "SARS-CoV-2")

    return features_dict


# Build the influenza feature cache.
def extract_influenza_features():
    """Build the influenza feature cache."""
    print("\n" + "="*60)
    print("Extracting Influenza features")
    print("="*60)

    output_path = os.path.join(OUTPUT_DIR, "influenza_features_with_ids.pkl")


    if os.path.exists(output_path):
        print(f"\n  [CACHE] Found existing cache: {output_path}")
        try:
            with open(output_path, 'rb') as f:
                cached_features = pickle.load(f)
            cached_count = len(cached_features.get('ids', []))
            print(f"  [CACHE] Cached features contain {cached_count} samples")


            fasta_path = Path(INFLUENZA_FASTA_DIR)
            fasta_files = list(fasta_path.glob("*.fasta")) + list(fasta_path.glob("*.fa"))
            if not fasta_files:
                future_file = fasta_path / "future.fasta"
                if future_file.exists():
                    fasta_files = [future_file]

            if fasta_files:
                fasta_count = sum(1 for _ in SeqIO.parse(str(fasta_files[0]), "fasta"))
                print(f"  [CACHE] FASTA contains {fasta_count} sequences")

                if cached_count == fasta_count:
                    print(f"  [CACHE] ✓ Cache matches FASTA (both have {cached_count} sequences)")
                    print(f"  [CACHE] Using cached features (delete cache file to re-extract)")
                    return cached_features
                else:
                    print(f"  [CACHE] ✗ Cache mismatch: cached={cached_count}, FASTA={fasta_count}")
                    print(f"  [INFO] Will re-extract features")
            else:
                print(f"  [CACHE] Using cached features (delete cache file to re-extract)")
                return cached_features
        except Exception as e:
            print(f"  [WARNING] Failed to load cache: {e}")
            print(f"  [INFO] Will re-extract features")


    sequences, ids = load_sars_or_influenza(
        INFLUENZA_FASTA_DIR,
        INFLUENZA_META_PATH,
        "Influenza"
    )

    if len(sequences) == 0:
        print("  [ERROR] No sequences loaded")
        return None


    features_dict = extract_features_batch(sequences, ids)


    save_features(features_dict, output_path, "Influenza")

    return features_dict


print("Feature extraction and saving functions ready.")




# Run the workflow for this script.
def main():
    """Run the workflow for this script."""
    print("="*60)
    print("Feature Extraction with IDs")
    print("="*60)
    print(f"\nConfiguration:")
    print(f"  DATA_PATH: {DATA_PATH}")
    print(f"  FASTA_DIR: {FASTA_DIR}")
    print(f"  OUTPUT_DIR: {OUTPUT_DIR}")
    print(f"\nFeature dimensions:")
    print(f"  CUB: {CUB_DIM}")
    print(f"  DINUC: {DINUC_DIM}")
    print(f"  CPB: {CPB_DIM}")
    print(f"  AA_FREQ: {AA_FREQ_DIM}")
    print(f"  BRIDGE_DINUC: {BRIDGE_DINUC_DIM}")
    print(f"  ADAPTATION: {ADAPTATION_DIM}")
    print(f"  ZOONOTIC: {ZOONOTIC_DIM}")
    print(f"\nTime split:")
    print(f"  Past: year < {FUTURE_YEAR_START} (2017 and earlier)")
    print(f"  Future: year >= {FUTURE_YEAR_START} (2018 and later)")
    

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"\n[INFO] Output directory created: {OUTPUT_DIR}")
    

    results = {}
    
    try:
        # 1. Past features
        results['past'] = extract_past_features()
    except Exception as e:
        print(f"\n[ERROR] Failed to extract past features: {e}")
        import traceback
        traceback.print_exc()
        results['past'] = None
    
    try:
        # 2. Future features
        results['future'] = extract_future_features()
    except Exception as e:
        print(f"\n[ERROR] Failed to extract future features: {e}")
        import traceback
        traceback.print_exc()
        results['future'] = None
    
    try:
        # 3. SARS features
        results['sars'] = extract_sars_features()
    except Exception as e:
        print(f"\n[ERROR] Failed to extract SARS features: {e}")
        import traceback
        traceback.print_exc()
        results['sars'] = None
    
    try:
        # 4. Influenza features
        results['influenza'] = extract_influenza_features()
    except Exception as e:
        print(f"\n[ERROR] Failed to extract influenza features: {e}")
        import traceback
        traceback.print_exc()
        results['influenza'] = None
    

    print("\n" + "="*60)
    print("Summary")
    print("="*60)
    
    for name, feats in results.items():
        if feats is not None:
            n_samples = len(feats['ids'])
            print(f"  {name.upper()}: ✓ {n_samples} samples")
        else:
            print(f"  {name.upper()}: ✗ Failed")
    
    print("\n" + "="*60)
    print("Feature extraction completed!")
    print("="*60)
    
    print(f"\nOutput files:")
    print(f"  1. {os.path.join(OUTPUT_DIR, 'past_features_with_ids.pkl')}")
    print(f"  2. {os.path.join(OUTPUT_DIR, 'future_features_with_ids.pkl')}")
    print(f"  3. {os.path.join(OUTPUT_DIR, 'sars_features_with_ids.pkl')}")
    print(f"  4. {os.path.join(OUTPUT_DIR, 'influenza_features_with_ids.pkl')}")
    
    print(f"\n[NEXT STEP] Update your prediction scripts to use these new feature files.")
    print("="*60)


if __name__ == "__main__":
    main()


#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extract mean-pooled Evo2 embeddings for viral sequences.

The script scans family folders under the configured FASTA dataset directory,
extracts past and future sequence embeddings, and saves NPZ files with sequence
IDs and embedding arrays.
"""

import os

from evhost.utils import get_config

CONFIG = get_config()

# Workflow overview:
# 1. Load the fine-tuned Evo2 checkpoint through BioNeMo.
# 2. Extract hidden states from the configured layer for each FASTA record.
# 3. Pool sequence embeddings and save per-family plus merged NPZ files.


os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ["LOCAL_RANK"] = "0"
os.environ["OPENBLAS_NUM_THREADS"] = "16"
os.environ["OMP_NUM_THREADS"] = "16"
os.environ["MKL_NUM_THREADS"] = "16"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:512"

import socket
import torch
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict
from tqdm import tqdm
from Bio import SeqIO

from evhost.utils import read_fasta


# Input data, checkpoint, and output paths. Update these entries when using a new dataset.
CHECKPOINT_PATH = os.path.join(CONFIG["model_root"], "evo2_finetuned/checkpoint")
MODEL_SIZE = "1b"

DATA_DIR = os.path.join(CONFIG["data_root"], "bert_infect_dataset")
OUTPUT_DIR = os.path.join(CONFIG["data_root"], "embeddings")


EXCLUDE_FOLDERS = {"000_phylogentic_tree"}

FUTURE_ONLY_FOLDERS = {"influenza_virus_future", "sarbecovirus_future"}


LAYER_NAME = "module.decoder.layers.12.mlp"
# Feature and model dimensions. These values must match the generated caches and checkpoints.
HIDDEN_DIM = 1920
MAX_SEQ_LENGTH = 8192
POOLING = "mean"
DEVICE_ID = 0
WINDOW_SIZE = 8192
WINDOW_OVERLAP = 1024
WINDOW_STRIDE = WINDOW_SIZE - WINDOW_OVERLAP
# Load BioNeMo Evo2 and expose a hidden-layer embedding interface.


class BioNeMoEvo2Embedder:
    """Load BioNeMo Evo2 and expose a hidden-layer embedding interface."""
    
    def __init__(self, checkpoint_dir: str, model_size: str = "1b", device_id: int = 0):
        self.checkpoint_dir = checkpoint_dir
        self.model_size = model_size
        self.device = f"cuda:{device_id}"
        self.device_id = device_id
        self.model = None
        self.tokenizer = None
        self._load_model()

    def _load_model(self):
        from pathlib import Path as PathlibPath
        from nemo.collections.llm.gpt.model.hyena import HYENA_MODEL_OPTIONS
        from nemo.collections.nlp.modules.common.tokenizer_utils import get_nmt_tokenizer
        from megatron.core.transformer.module import Float16Module
        from bionemo.llm.utils.weight_utils import load_weights_sharded_inplace_nemo2_to_mcore
        from megatron.core import parallel_state
        from megatron.core.tensor_parallel import random as tp_random
        
        print(f"[LOAD] Loading model on GPU {self.device_id}")
        torch.cuda.set_device(self.device_id)
        
        if not torch.distributed.is_initialized():
            def find_free_port():
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    s.bind(('', 0))
                    return s.getsockname()[1]
            
            os.environ.setdefault("MASTER_ADDR", "localhost")
            os.environ.setdefault("MASTER_PORT", str(find_free_port()))
            os.environ.setdefault("RANK", "0")
            os.environ.setdefault("WORLD_SIZE", "1")
            os.environ.setdefault("LOCAL_RANK", str(self.device_id))
            torch.distributed.init_process_group(backend='nccl', world_size=1, rank=0)
        
        if not parallel_state.is_initialized():
            parallel_state.initialize_model_parallel(
                tensor_model_parallel_size=1, pipeline_model_parallel_size=1, context_parallel_size=1)
        
        tp_random.model_parallel_cuda_manual_seed(42)
        
        if self.model_size in HYENA_MODEL_OPTIONS:
            self.config = HYENA_MODEL_OPTIONS[self.model_size]()
        else:
            from bionemo.evo2.models.mamba import MAMBA_MODEL_OPTIONS
            if self.model_size in MAMBA_MODEL_OPTIONS:
                self.config = MAMBA_MODEL_OPTIONS[self.model_size]()
            else:
                raise ValueError(f"Unknown model size: {self.model_size}")
        
        self.tokenizer = get_nmt_tokenizer("byte-level")
        raw_model = self.config.configure_model(self.tokenizer).eval().to(self.device)
        load_weights_sharded_inplace_nemo2_to_mcore(raw_model, PathlibPath(self.checkpoint_dir), set())
        self.model = Float16Module(self.config, raw_model)
        self._backbone = self.model
        print(f"[LOAD] Model loaded successfully")
    
    def forward_with_hook(self, input_ids: torch.Tensor, layer_name: str) -> torch.Tensor:
        embedding = {}
        handle = None
        
        def hook_fn(module, input, output):
            if isinstance(output, tuple):
                out = output[0]
            elif isinstance(output, dict):
                out = output.get('hidden_states', output.get('last_hidden_state', list(output.values())[0]))
            else:
                out = output
            out = out.detach().float()
            if len(out.shape) == 3 and out.shape[1] == 1:
                out = out.permute(1, 0, 2)
            embedding['output'] = out
        
        try:
            layer = self.model.get_submodule(layer_name)
            handle = layer.register_forward_hook(hook_fn)
        except Exception as e:
            print(f"[WARN] Layer '{layer_name}' not found: {e}")
            return None
        
        try:
            with torch.no_grad():
                position_ids = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0).expand(input_ids.shape[0], -1)
                _ = self._backbone(input_ids=input_ids, position_ids=position_ids, attention_mask=None)
            return embedding.get('output')
        finally:
            if handle:
                handle.remove()




# Clean each sequence, tokenize it, run Evo2, and pool hidden states into one vector.
@torch.no_grad()
def _extract_single_chunk(embedder: "BioNeMoEvo2Embedder", chunk_seq: str,
                          layer_name: str, pooling: str) -> np.ndarray | None:
    """Extract and pool a single chunk embedding. Return None on failure."""
    tokens = embedder.tokenizer.text_to_ids(chunk_seq)
    if not tokens or len(tokens) < 4:
        return None

    input_ids = torch.tensor([tokens], dtype=torch.long, device=embedder.device)
    emb = embedder.forward_with_hook(input_ids, layer_name)
    del input_ids

    if emb is None:
        return None

    emb_pooled = emb.mean(dim=1) if pooling == "mean" else emb[:, -1, :]
    return emb_pooled.cpu().numpy().squeeze(0)


def _split_into_windows(seq: str, window_size: int, stride: int) -> List[str]:
    """Split a long sequence into overlapping windows."""
    if len(seq) <= window_size:
        return [seq]

    chunks = []
    start = 0
    while start < len(seq):
        end = min(start + window_size, len(seq))
        chunks.append(seq[start:end])
        if end == len(seq):
            break
        start += stride
    return chunks


@torch.no_grad()
def extract_embeddings(embedder: BioNeMoEvo2Embedder, sequences: List[Tuple[str, str]],
                       layer_name: str = LAYER_NAME, max_length: int = MAX_SEQ_LENGTH,
                       pooling: str = POOLING, hidden_dim: int = HIDDEN_DIM,
                       window_size: int = WINDOW_SIZE,
                       window_overlap: int = WINDOW_OVERLAP) -> Tuple[np.ndarray, List[str]]:
    """Extract sequence embeddings with sliding windows for long sequences."""

    if window_size < 4:
        raise ValueError("window_size must be at least 4")
    if window_overlap < 0 or window_overlap >= window_size:
        raise ValueError("window_overlap must be in the range [0, window_size)")
    if max_length is not None and max_length < 4:
        raise ValueError("max_length must be at least 4 when set")

    if max_length:
        window_size = min(window_size, max_length)

    stride = window_size - window_overlap

    embeddings = []
    ids = []
    
    for seq_id, seq in tqdm(sequences, desc="Extracting"):
        try:
            truncate_to = max_length if max_length else None
            processed_seq = seq.upper().replace("U", "T")
            processed_seq = processed_seq[:truncate_to]
            valid_chars = set('ACGTN')
            processed_seq = ''.join(c if c in valid_chars else 'N' for c in processed_seq)
            
            if len(processed_seq) < 4:
                embeddings.append(np.zeros(hidden_dim, dtype=np.float32))
                ids.append(seq_id)
                continue

            if len(processed_seq) <= window_size:
                emb_np = _extract_single_chunk(embedder, processed_seq, layer_name, pooling)
                if emb_np is not None and np.isfinite(emb_np).all():
                    embeddings.append(emb_np)
                else:
                    embeddings.append(np.zeros(hidden_dim, dtype=np.float32))
            else:
                chunk_embs = []
                for chunk in _split_into_windows(processed_seq, window_size, stride):
                    if len(chunk) < 4:
                        continue
                    emb_np = _extract_single_chunk(embedder, chunk, layer_name, pooling)
                    if emb_np is not None and np.isfinite(emb_np).all():
                        chunk_embs.append(emb_np)

                if chunk_embs:
                    merged = np.mean(np.stack(chunk_embs, axis=0), axis=0)
                    embeddings.append(merged.astype(np.float32))
                else:
                    embeddings.append(np.zeros(hidden_dim, dtype=np.float32))

            ids.append(seq_id)
        except Exception as e:
            print(f"[ERROR] {seq_id}: {e}")
            embeddings.append(np.zeros(hidden_dim, dtype=np.float32))
            ids.append(seq_id)
        
        if len(embeddings) % 50 == 0:
            torch.cuda.empty_cache()
    
    return np.vstack(embeddings), ids


# Save embeddings and sequence IDs in NPZ format.
def save_embeddings(embeddings: np.ndarray, ids: List[str], output_path: str):
    """Save embeddings and sequence IDs in NPZ format."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.savez(output_path, embeddings=embeddings, ids=np.array(ids))
    print(f"[SAVE] {output_path} ({len(ids)} sequences)")


# Run the script workflow from data loading through output generation.
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("=" * 60)
    print("Loading model...")
    print("=" * 60)
    embedder = BioNeMoEvo2Embedder(CHECKPOINT_PATH, MODEL_SIZE, DEVICE_ID)
    

    data_path = Path(DATA_DIR)
    folders = [f for f in data_path.iterdir() if f.is_dir() and f.name not in EXCLUDE_FOLDERS]
    folders = sorted(folders, key=lambda x: x.name)
    
    print(f"\n[INFO] Found {len(folders)} virus family folders")
    

    all_past_emb, all_past_ids = [], []
    all_future_emb, all_future_ids = [], []
    all_future_no_special_emb, all_future_no_special_ids = [], []
    

    for folder in folders:
        folder_name = folder.name
        output_folder = Path(OUTPUT_DIR) / folder_name
        os.makedirs(output_folder, exist_ok=True)
        
        print(f"\n{'='*60}")
        print(f"Processing: {folder_name}")
        print("=" * 60)
        
        is_future_only = folder_name in FUTURE_ONLY_FOLDERS
        

        if not is_future_only:
            past_file = folder / "past.fasta"
            if past_file.exists():
                print(f"\n[PAST] {past_file}")
                sequences = read_fasta(str(past_file))
                print(f"  Sequences: {len(sequences)}")
                
                if sequences:
                    emb, ids = extract_embeddings(embedder, sequences)
                    save_embeddings(emb, ids, str(output_folder / "past_embeddings.npz"))
                    all_past_emb.append(emb)
                    all_past_ids.extend(ids)
            else:
                print(f"[WARN] {past_file} not found")
        

        future_file = folder / "future.fasta"
        

        if folder_name == "influenza_virus_future":
            future_file = folder / "influenza_virus" / "future.fasta"
        elif folder_name == "sarbecovirus_future":
            future_file = folder / "sarbecovirus" / "future.fasta"
        
        if future_file.exists():
            print(f"\n[FUTURE] {future_file}")
            sequences = read_fasta(str(future_file))
            print(f"  Sequences: {len(sequences)}")
            
            if sequences:
                emb, ids = extract_embeddings(embedder, sequences)
                save_embeddings(emb, ids, str(output_folder / "future_embeddings.npz"))
                all_future_emb.append(emb)
                all_future_ids.extend(ids)
                

                if not is_future_only:
                    all_future_no_special_emb.append(emb)
                    all_future_no_special_ids.extend(ids)
        else:
            print(f"[WARN] {future_file} not found")
        
        torch.cuda.empty_cache()
    

    print(f"\n{'='*60}")
    print("Saving merged embeddings...")
    print("=" * 60)
    

    if all_past_emb:
        merged_past = np.vstack(all_past_emb)
        save_embeddings(merged_past, all_past_ids, str(Path(OUTPUT_DIR) / "all_past_embeddings.npz"))
    

    if all_future_emb:
        merged_future = np.vstack(all_future_emb)
        save_embeddings(merged_future, all_future_ids, str(Path(OUTPUT_DIR) / "all_future_embeddings_with_special.npz"))
    

    if all_future_no_special_emb:
        merged_future_no_special = np.vstack(all_future_no_special_emb)
        save_embeddings(merged_future_no_special, all_future_no_special_ids, 
                       str(Path(OUTPUT_DIR) / "all_future_embeddings.npz"))
    

    if all_past_emb and all_future_emb:
        all_emb = np.vstack(all_past_emb + all_future_emb)
        all_ids = all_past_ids + all_future_ids
        save_embeddings(all_emb, all_ids, str(Path(OUTPUT_DIR) / "all_embeddings_with_special.npz"))
    

    if all_past_emb and all_future_no_special_emb:
        all_emb_no_special = np.vstack(all_past_emb + all_future_no_special_emb)
        all_ids_no_special = all_past_ids + all_future_no_special_ids
        save_embeddings(all_emb_no_special, all_ids_no_special, str(Path(OUTPUT_DIR) / "all_embeddings.npz"))
    
    print(f"\n{'='*60}")
    print("Summary:")
    print("=" * 60)
    print(f"  Total past sequences: {len(all_past_ids)}")
    print(f"  Total future sequences (with special): {len(all_future_ids)}")
    print(f"  Total future sequences (without special): {len(all_future_no_special_ids)}")
    print(f"  Total sequences (with special): {len(all_past_ids) + len(all_future_ids)}")
    print(f"  Total sequences (without special): {len(all_past_ids) + len(all_future_no_special_ids)}")
    print(f"\n[DONE] All embeddings saved to: {OUTPUT_DIR}")


# Update sars embeddings.
def update_sars_embeddings():
    """Update sars embeddings."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("UPDATE MODE: Re-extracting SARS-CoV-2 embeddings")
    print("=" * 60)


    embedder = BioNeMoEvo2Embedder(CHECKPOINT_PATH, MODEL_SIZE, DEVICE_ID)


    sars_folder = Path(DATA_DIR) / "sarbecovirus_future" / "sarbecovirus"
    sars_fasta = sars_folder / "future.fasta"
    if not sars_fasta.exists():
        raise FileNotFoundError(f"SARS fasta not found: {sars_fasta}")

    print(f"\n[SARS] Reading: {sars_fasta}")
    sequences = read_fasta(str(sars_fasta))
    print(f"  Sequences: {len(sequences)}")

    sars_emb_new, sars_ids_new = extract_embeddings(embedder, sequences)


    sars_output = Path(OUTPUT_DIR) / "sarbecovirus_future" / "future_embeddings.npz"
    save_embeddings(sars_emb_new, sars_ids_new, str(sars_output))


    merged_path = Path(OUTPUT_DIR) / "all_future_embeddings_with_special.npz"
    if merged_path.exists():
        print(f"\n[MERGE] Updating: {merged_path}")
        old_data = np.load(str(merged_path))
        old_emb = old_data['embeddings']
        old_ids = list(old_data['ids'])


        old_sars_path = Path(OUTPUT_DIR) / "sarbecovirus_future" / "future_embeddings.npz"
        sars_ids_old_set = set()

        sars_ids_new_set = set(sars_ids_new)


        backup_path = Path(OUTPUT_DIR) / "sarbecovirus_future" / "future_embeddings_backup.npz"
        if backup_path.exists():
            old_sars_data = np.load(str(backup_path))
            sars_ids_old_set = set(old_sars_data['ids'])

        all_sars_ids = sars_ids_old_set | sars_ids_new_set


        keep_mask = np.array([id_str not in all_sars_ids for id_str in old_ids])
        kept_emb = old_emb[keep_mask]
        kept_ids = [old_ids[i] for i in range(len(old_ids)) if keep_mask[i]]

        print(f"  Old total: {len(old_ids)}, Removed SARS: {(~keep_mask).sum()}, Kept: {len(kept_ids)}")


        new_emb = np.vstack([kept_emb, sars_emb_new])
        new_ids = kept_ids + sars_ids_new


        backup_merged = str(merged_path).replace('.npz', '_backup.npz')
        if not os.path.exists(backup_merged):
            os.rename(str(merged_path), backup_merged)
            print(f"  Backed up old file to: {backup_merged}")

        save_embeddings(new_emb, new_ids, str(merged_path))
        print(f"  New total: {len(new_ids)} (added {len(sars_ids_new)} SARS sequences)")
    else:
        print(f"[WARN] Merged file not found: {merged_path}, skipping merge")


    all_merged_path = Path(OUTPUT_DIR) / "all_embeddings_with_special.npz"
    if all_merged_path.exists():
        print(f"\n[MERGE] Updating: {all_merged_path}")
        old_data = np.load(str(all_merged_path))
        old_emb = old_data['embeddings']
        old_ids = list(old_data['ids'])

        keep_mask = np.array([id_str not in all_sars_ids for id_str in old_ids])
        kept_emb = old_emb[keep_mask]
        kept_ids = [old_ids[i] for i in range(len(old_ids)) if keep_mask[i]]

        new_emb = np.vstack([kept_emb, sars_emb_new])
        new_ids = kept_ids + sars_ids_new

        backup_all = str(all_merged_path).replace('.npz', '_backup.npz')
        if not os.path.exists(backup_all):
            os.rename(str(all_merged_path), backup_all)
            print(f"  Backed up old file to: {backup_all}")

        save_embeddings(new_emb, new_ids, str(all_merged_path))
        print(f"  New total: {len(new_ids)}")

    print(f"\n[DONE] SARS embeddings updated successfully")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--update-sars":
        update_sars_embeddings()
    else:
        main()


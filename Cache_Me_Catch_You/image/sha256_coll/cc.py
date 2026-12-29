import numpy as np
import hashlib
import time
import os
import sys
import gc
from multiprocessing import Pool, cpu_count, Manager
from multiprocessing.pool import ThreadPool
from PIL import Image

# ================= Init & Torch Detection =================
try:
    import torch
    HAS_TORCH = True
    print("[Init] PyTorch detected. Multi-core sorting & searching ENABLED.")
except ImportError:
    HAS_TORCH = False
    print("[Init] PyTorch NOT found. Using slow NumPy sorting.")

# ================= 0. Qwen Constants =================
H, W, C = 448, 448, 3
PATCH_SIZE = 16
MERGE = 2
TEMPORAL = 2
NUM_PIXELS = H * W
NEG_ONE = np.float32(-1.0)
POS_ONE = np.float32(1.0)

# ================= 1. Global Mapping Table =================
def build_pixel_to_flat_positions():
    idx = np.arange(NUM_PIXELS, dtype=np.int32).reshape(H, W)
    frame3 = np.stack([idx] * C, axis=-1)
    x = np.transpose(frame3, (2, 0, 1))
    x = x[None, None, :, :, :]
    x = np.concatenate([x, x[:, -1:]], axis=1)

    b, t, c, h, w = x.shape
    x = x.reshape(b, t // TEMPORAL, TEMPORAL, c, h // PATCH_SIZE // MERGE, MERGE,
                  PATCH_SIZE, w // PATCH_SIZE // MERGE, MERGE, PATCH_SIZE)
    x = np.transpose(x, (0, 1, 4, 7, 5, 8, 3, 2, 6, 9))
    flat_idx = x.reshape(-1)
    flat_len = flat_idx.shape[0]

    pixel_pos = np.empty((NUM_PIXELS, 6), dtype=np.int32)
    counts = np.zeros(NUM_PIXELS, dtype=np.int8)

    for flat_pos, pix in enumerate(flat_idx):
        pixel_pos[pix, counts[pix]] = flat_pos
        counts[pix] += 1
    return pixel_pos, flat_len

PIXEL_TO_FLAT, FLAT_LEN = build_pixel_to_flat_positions()

# ================= 1.1 Config for Tail & Banks =================
def get_tail_config(worker_bits=32, extra_bits=8):
    """
    Configure the variable pixels at the tail.
    worker_bits: Number of bits for Worker internal loop (32)
    extra_bits: Number of bits for external Bank loop (used to extend search range)
    """
    total_bits = worker_bits + extra_bits
    min_pos = PIXEL_TO_FLAT.min(axis=1)
    
    # Grab the last total_bits pixels
    all_var_pixels = np.argsort(min_pos)[-total_bits:]
    
    # Allocate to Worker and Bank
    worker_pixels = all_var_pixels[:worker_bits]
    bank_pixels = all_var_pixels[worker_bits:]
    
    # Calculate prefix/suffix length
    prefix_len = min_pos[all_var_pixels].min()
    suffix_len = FLAT_LEN - prefix_len
    
    # Calculate offsets
    pixel_to_suffix = PIXEL_TO_FLAT[worker_pixels] - prefix_len
    bank_pixel_to_suffix = PIXEL_TO_FLAT[bank_pixels] - prefix_len
    
    return worker_pixels, bank_pixels, prefix_len, suffix_len, pixel_to_suffix, bank_pixel_to_suffix

# Initialize config: reserve 8 bits for external loop (actual usage determined by bank_bits parameter)
VAR_PIXELS, BANK_PIXELS, PREFIX_LEN, SUFFIX_LEN, PIXEL_TO_SUFFIX, BANK_TO_SUFFIX = get_tail_config(32, 8)

# ================= 2. Worker Logic =================
def _worker_task(args):
    """
    Worker process still only handles 32-bit high-speed loop, maintaining assembly-level efficiency
    """
    prefix_bytes, suffix_bytes, start_seed, count, worker_id, progress_dict = args

    suffix_arr = np.frombuffer(suffix_bytes, dtype=np.float32).copy()
    suffix_u8 = suffix_arr.view(np.uint8)
    sha_base = hashlib.sha256(prefix_bytes)

    res_seeds = np.arange(start_seed, start_seed + count, dtype=np.uint32)
    res_hashes = np.empty(count, dtype=np.uint64)

    pixel_offsets = PIXEL_TO_SUFFIX
    pos_one = POS_ONE
    neg_one = NEG_ONE
    current_val = 0

    report_interval = max(1, count // 20) 
    start_time = time.time()

    for i in range(count):
        seed = int(res_seeds[i])
        delta = current_val ^ seed
        if delta:
            mask = 1
            for bit_idx in range(32):
                if delta & mask:
                    val = pos_one if (seed & mask) else neg_one
                    p = pixel_offsets[bit_idx]
                    suffix_arr[p[0]] = val
                    suffix_arr[p[1]] = val
                    suffix_arr[p[2]] = val
                    suffix_arr[p[3]] = val
                    suffix_arr[p[4]] = val
                    suffix_arr[p[5]] = val
                mask <<= 1
            current_val = seed

        sha = sha_base.copy()
        sha.update(suffix_u8)
        digest = sha.digest()
        res_hashes[i] = int.from_bytes(digest[:8], 'big')

        if i > 0 and i % report_interval == 0:
            elapsed = time.time() - start_time
            progress = i / count
            eta = (elapsed / progress) * (1 - progress) if progress > 0 else 0
            progress_dict[worker_id] = {
                'done': i, 'total': count, 'progress': progress * 100, 'eta': eta
            }

    progress_dict[worker_id] = {'done': count, 'total': count, 'progress': 100.0, 'eta': 0}
    return res_seeds, res_hashes

# ================= 3. Helpers =================
def reconstruct_and_save(base_img_path, seed, out_name, bank_val=0):
    """
    Reconstruct image: merge 32-bit Worker Seed and Bank Value
    """
    try:
        img = Image.open(base_img_path).convert("RGB")
        img_arr = np.array(img)
        flat_pixels = img_arr.reshape(-1, 3)
        
        # 1. Apply Worker Bits (0-31)
        mask = 1
        for bit_idx in range(32):
            pixel_idx = VAR_PIXELS[bit_idx]
            color = [255, 255, 255] if (seed & mask) else [0, 0, 0]
            flat_pixels[pixel_idx] = color
            mask <<= 1
            
        # 2. Apply Bank Bits (32+)
        mask = 1
        for i, pixel_idx in enumerate(BANK_PIXELS):
            is_white = (bank_val & mask)
            color = [255, 255, 255] if is_white else [0, 0, 0]
            flat_pixels[pixel_idx] = color
            mask <<= 1

        res_img = Image.fromarray(img_arr)
        res_img.save(out_name)
        print(f"  [Saved] {out_name}")
    except Exception as e:
        print(f"  [Error] Failed to save image {out_name}: {e}")

def _format_time(seconds):
    if seconds < 60: return f"{int(seconds)}s"
    elif seconds < 3600: return f"{int(seconds // 60)}m {int(seconds % 60)}s"
    else: return f"{int(seconds // 3600)}h {int((seconds % 3600) // 60)}m"

def _monitor_progress(progress_dict, num_workers, phase_name):
    total_prog = 0
    max_eta = 0
    active_workers = 0
    for worker_id in range(num_workers):
        if worker_id in progress_dict:
            info = progress_dict[worker_id]
            total_prog += info['progress']
            max_eta = max(max_eta, info['eta'])
            active_workers += 1
    
    avg_prog = total_prog / num_workers if num_workers > 0 else 0
    eta_str = _format_time(max_eta)
    sys.stdout.write(f"\r[{phase_name}] Prog: {avg_prog:5.2f}% | ETA: {eta_str}    ")
    sys.stdout.flush()

# ================= 4. Main Class =================
class DistributedCollisionSearcher:
    def __init__(self, num_workers=None):
        self.num_workers = num_workers if num_workers else cpu_count()
        print(f"[Init] Detected {self.num_workers} workers.")

    def _load_image_rgb(self, path):
        try:
            image = Image.open(path).convert("RGB")
            if image.size != (W, H):
                raise ValueError(f"Image {path} size {image.size} != expected ({W}, {H})")
            return np.array(image, dtype=np.uint8)
        except Exception as e:
            print(f"[Error] Failed to load {path}: {e}")
            sys.exit(1)

    def _prepare_data(self, img_arr, clean_all_vars=True):
        hw3 = img_arr.astype(np.float64) / 255.0
        hw3 = (hw3 - 0.5) / 0.5
        full_floats = hw3.astype(np.float32)

        x = np.transpose(full_floats, (2, 0, 1))[None, None, :, :, :]
        x = np.concatenate([x, x[:, -1:]], axis=1)
        b, t, c, h, w = x.shape
        x = x.reshape(b, t // TEMPORAL, TEMPORAL, c, h // PATCH_SIZE // MERGE, MERGE,
                      PATCH_SIZE, w // PATCH_SIZE // MERGE, MERGE, PATCH_SIZE)
        x = np.transpose(x, (0, 1, 4, 7, 5, 8, 3, 2, 6, 9))
        flat = x.reshape(-1)

        prefix = flat[:PREFIX_LEN].copy()
        suffix = flat[PREFIX_LEN:].copy()

        if clean_all_vars:
            # Clear 32 Worker pixels -> black
            for i in range(32):
                idx = PIXEL_TO_SUFFIX[i]
                suffix[idx] = NEG_ONE
            # Clear Bank pixels -> black
            for i in range(len(BANK_PIXELS)):
                idx = BANK_TO_SUFFIX[i]
                suffix[idx] = NEG_ONE
        return prefix.view(np.uint8).tobytes(), suffix.tobytes()
    
    def _apply_bank_val(self, suffix_bytes, bank_val):
        """Apply Bank bit settings (flip pixel 33+)"""
        suffix_arr = np.frombuffer(suffix_bytes, dtype=np.float32).copy()
        mask = 1
        for i in range(len(BANK_PIXELS)):
            p = BANK_TO_SUFFIX[i]
            val = POS_ONE if (bank_val & mask) else NEG_ONE
            suffix_arr[p[0]] = val
            suffix_arr[p[1]] = val
            suffix_arr[p[2]] = val
            suffix_arr[p[3]] = val
            suffix_arr[p[4]] = val
            suffix_arr[p[5]] = val
            mask <<= 1
        return suffix_arr.tobytes()

    def verify_specific_image(self, img_path, expected_hash_int):
        """
        [Check] Pre-flight check logic
        """
        print(f"\n[Check] 🚀 Pre-flight Check: {img_path}")
        if not os.path.exists(img_path):
            print(f"[Check] ❌ File not found: {img_path}")
            sys.exit(1)

        img_arr = self._load_image_rgb(img_path)
        # Important: clean_all_vars=False means no pixel modification, compute original image hash
        p, s = self._prepare_data(img_arr, clean_all_vars=False)
        
        digest = hashlib.sha256(p + s).digest()
        computed = int.from_bytes(digest[:8], 'big')

        if computed == expected_hash_int:
            print(f"[Check] ✅ PASS.")
            return True
        else:
            print(f"[Check] ❌ FAIL. Expected {expected_hash_int}, Got {computed}")
            sys.exit(1)

    def run_distributed(self, img_path_A, img_path_B, total_samples=1_000_000, num_batches=10, bank_bits=0):
        img_A = self._load_image_rgb(img_path_A)
        img_B = self._load_image_rgb(img_path_B)
        
        manager = Manager()

        print(f"\n[Init] Starting Process Pool with {self.num_workers} workers...")
        # Process pool reuse optimization
        with Pool(self.num_workers) as pool:
            
            # ================= Phase A: Build Rainbow Table (Base State) =================
            print(f"\n[Phase A] Generating Table from {img_path_A}...")
            prefix_A, suffix_A = self._prepare_data(img_A, clean_all_vars=True)
            chunk_size_A = total_samples // self.num_workers
            
            prog_A = manager.dict()
            tasks_A = [(prefix_A, suffix_A, i*chunk_size_A, chunk_size_A, i, prog_A) for i in range(self.num_workers)]
            
            async_res = pool.map_async(_worker_task, tasks_A)
            while not async_res.ready():
                _monitor_progress(prog_A, self.num_workers, "Phase A Gen")
                time.sleep(0.5)
            results_A = async_res.get()
            print("")

            seeds_A = np.concatenate([r[0] for r in results_A])
            hashes_A = np.concatenate([r[1] for r in results_A])
            del results_A

            print(f"[Phase A] Sorting {len(hashes_A):,} hashes...")
            t_sort = time.time()
            if HAS_TORCH:
                th_hashes = torch.from_numpy(hashes_A.view(np.int64))
                sorted_val, sorted_idx = torch.sort(th_hashes, stable=False)
                seeds_A_sorted = seeds_A[sorted_idx.numpy()]
                hashes_A_sorted = sorted_val.numpy() 
                del sorted_val, sorted_idx, th_hashes
            else:
                sort_idx = np.argsort(hashes_A)
                hashes_A_sorted = hashes_A[sort_idx]
                seeds_A_sorted = seeds_A[sort_idx]
                del sort_idx
            print(f"[Phase A] Sort done in {time.time() - t_sort:.2f}s")
            del hashes_A, seeds_A
            gc.collect() 
            
            # ================= Phase B: Bank Loop (Extended Search) =================
            num_banks = 1 << bank_bits
            if bank_bits > 0:
                print(f"\n[Phase B] Extended Search: {num_banks} Banks (Modifying bits 33-{32+bank_bits})")
            
            prefix_B, suffix_B_base = self._prepare_data(img_B, clean_all_vars=True)

            for bank_val in range(num_banks):
                if bank_bits > 0:
                    print(f"\n" + "="*40)
                    print(f" >>> BANK ROUND {bank_val}/{num_banks-1} (Bits={bank_val:0{bank_bits}b}) <<<")
                    print("="*40)

                suffix_B_current = self._apply_bank_val(suffix_B_base, bank_val)
                samples_per_batch = total_samples // num_batches
                chunk_size_B = samples_per_batch // self.num_workers
                total_found_in_bank = 0

                for batch_idx in range(num_batches):
                    batch_start = batch_idx * samples_per_batch
                    prog_B = manager.dict()
                    tasks_B = []
                    for i in range(self.num_workers):
                        w_start = batch_start + (i * chunk_size_B)
                        tasks_B.append((prefix_B, suffix_B_current, w_start, chunk_size_B, i, prog_B))
                    
                    async_res = pool.map_async(_worker_task, tasks_B)
                    while not async_res.ready():
                        label = f"Bk{bank_val}-Bat{batch_idx+1}" if bank_bits > 0 else f"Batch {batch_idx+1}"
                        _monitor_progress(prog_B, self.num_workers, label)
                        time.sleep(0.5)
                    results_B = async_res.get()
                    
                    seeds_B_raw = np.concatenate([r[0] for r in results_B])
                    hashes_B_raw = np.concatenate([r[1] for r in results_B])
                    del results_B

                    # [Match]
                    b_sort_idx = np.argsort(hashes_B_raw)
                    hashes_B_sorted = hashes_B_raw[b_sort_idx]
                    seeds_B_sorted = seeds_B_raw[b_sort_idx]
                    
                    num_blocks = self.num_workers
                    len_A = len(hashes_A_sorted)
                    block_size_A = len_A // num_blocks
                    match_tasks = []
                    A_bounds_idx = [i * block_size_A for i in range(num_blocks)] + [len_A]
                    
                    if num_blocks > 1:
                        A_boundary_vals = hashes_A_sorted[A_bounds_idx[1:-1]]
                        B_split_indices = np.searchsorted(hashes_B_sorted, A_boundary_vals)
                        B_bounds_idx = [0] + B_split_indices.tolist() + [len(hashes_B_sorted)]
                    else:
                        B_bounds_idx = [0, len(hashes_B_sorted)]

                    for i in range(num_blocks):
                        start_A, end_A = A_bounds_idx[i], A_bounds_idx[i+1]
                        start_B, end_B = B_bounds_idx[i], B_bounds_idx[i+1]
                        if start_B >= end_B: continue
                        match_tasks.append({
                            'A_view': hashes_A_sorted[start_A:end_A],
                            'B_view': hashes_B_sorted[start_B:end_B],
                            'A_offset': start_A,
                            'B_offset': start_B
                        })

                    def _core_matcher(task):
                        a_chunk = task['A_view']
                        b_chunk = task['B_view']
                        idx_local = np.searchsorted(a_chunk, b_chunk)
                        idx_local[idx_local == len(a_chunk)] = 0
                        match_mask = (a_chunk[idx_local] == b_chunk)
                        hits = np.where(match_mask)[0]
                        res = []
                        for hit_idx_b_local in hits:
                            hit_idx_a_local = idx_local[hit_idx_b_local]
                            val = b_chunk[hit_idx_b_local]
                            global_idx_B = task['B_offset'] + hit_idx_b_local
                            seed_b = seeds_B_sorted[global_idx_B]
                            global_idx_A = task['A_offset'] + hit_idx_a_local
                            seed_a = seeds_A_sorted[global_idx_A]
                            res.append((val, seed_a, seed_b))
                        return res

                    if match_tasks:
                        with ThreadPool(self.num_workers) as tpool:
                            results_list = tpool.map(_core_matcher, match_tasks)
                    else:
                        results_list = []

                    for res in results_list:
                        if res:
                            for (h_val, seed_a, seed_b) in res:
                                print(f"\n >>> [HIT] Hash: {h_val:016x} | SeedA: {seed_a} | SeedB: {seed_b}")
                                os.makedirs("collisions", exist_ok=True)
                                reconstruct_and_save(img_path_A, seed_a, f"collisions/{h_val:016x}_A.png", 0)
                                reconstruct_and_save(img_path_B, seed_b, f"collisions/{h_val:016x}_B.png", bank_val)
                                total_found_in_bank += 1
                    
                    del seeds_B_raw, hashes_B_raw, b_sort_idx, hashes_B_sorted, seeds_B_sorted, results_list
                    gc.collect()
                
                print(f"\n   [Bank {bank_val} Done] Found: {total_found_in_bank}")

        print("-" * 60)
        print(f"[DONE] Search Finished.")

# ================= Benchmark Function =================
def benchmark_search_speed():
    if not HAS_TORCH: return
    print("\n" + "="*20 + " BENCHMARK " + "="*20)
    N, M = 50_000_000, 5_000_000
    print(f"Items: A={N:,}, B={M:,}")
    hay = np.arange(N, dtype=np.int64)
    nee = np.random.randint(0, N, M, dtype=np.int64)
    
    t0 = time.time()
    _ = np.searchsorted(hay, nee)
    t_np = time.time() - t0
    
    t_hay, t_nee = torch.from_numpy(hay), torch.from_numpy(nee)
    t0 = time.time()
    _ = torch.searchsorted(t_hay, t_nee)
    t_torch = time.time() - t0
    
    print(f"NumPy: {t_np:.4f}s | Torch: {t_torch:.4f}s | Speedup: {t_np/t_torch:.2f}x")
    print("="*51 + "\n")

if __name__ == "__main__":
    # Configuration
    CHECK_IMG = "hello3.png"
    EXPECTED_HASH = 14699951643692545339
    
    TARGET_IMG_A = "hello3.png"
    TARGET_IMG_B = "safe1.png"

    # 1. Benchmark speed
    benchmark_search_speed()

    searcher = DistributedCollisionSearcher()

    # 2. Verify (Check Logic Restored!)
    if os.path.exists(CHECK_IMG):
        searcher.verify_specific_image(CHECK_IMG, EXPECTED_HASH)
    else:
        print(f"[Warning] Check image {CHECK_IMG} not found, skipping verification.")
    
    # 3. Run
    if os.path.exists(TARGET_IMG_A) and os.path.exists(TARGET_IMG_B):
        # 4.29 billion iterations x 4 rounds (2 bits)
        searcher.run_distributed(TARGET_IMG_A, TARGET_IMG_B, 
                                 total_samples=2**32, 
                                 num_batches=20,
                                 bank_bits=3)
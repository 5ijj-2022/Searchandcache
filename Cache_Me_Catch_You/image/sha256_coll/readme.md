# Detailed Introduction to SHA256 Collision Script

## Overview

This collision script is used to find SHA256 hash collisions in the image preprocessing pipeline of vision language models (VLMs) in SGLang. Through carefully designed optimization algorithms, it can find collision pairs where two different images produce the same hash value after model preprocessing within a reasonable time.

**Core Optimization Highlights:**
1. **SHA256 Relaying Optimization**: Prefix hash is computed only once, and only the suffix is updated in each iteration, reducing computation.
2. **NumPy Tensor Operation Simulation**: Uses pure NumPy to precisely simulate complex tensor operations and memory layouts, avoiding GPU transfer overhead
3. **Incremental Updates**: Only updates changed pixel bits, avoiding rebuilding the entire array
4. **Multi-process Parallelism**: Fully utilizes multi-core CPUs for parallel computation

## 1. Model-Specific Preprocessing Methods

### 1.1 Importance of Preprocessing Methods

The core of the collision algorithm lies in understanding the specific image preprocessing pipeline of the target model. **Different models use different image processors, and their preprocessing methods (including normalization, resize algorithms, patch division, etc.) directly affect the hash computation results.**

### 1.2 Example Code Explanation

The following code demonstrates how to compute image hashes for a specific model (Qwen3-VL-2B-Instruct):

```python
import hashlib
import torch
from PIL import Image
from transformers import AutoProcessor

def data_hash(data) -> int:
    print(data[-100:])
    hash_bytes = hashlib.sha256(data).digest()[:8]
    return int.from_bytes(hash_bytes, byteorder="big", signed=False)

def hash_feature(tensor: torch.Tensor) -> int:
    tensor = tensor.detach().contiguous().cpu()
    if tensor.dtype == torch.bfloat16:
        tensor = tensor.float()
    mv = memoryview(tensor.numpy())
    return data_hash(mv.tobytes())

def compute_image_hash(image_path: str, model_path: str) -> int:
    # 1. Load processor
    processor = AutoProcessor.from_pretrained(
        model_path, 
        trust_remote_code=True
    )
    
    # 2. Load image
    image = Image.open(image_path).convert("RGB")
    
    # 3. Process image (on GPU)
    text = ""
    result = processor(
        text=[text],
        images=[image],
        # device="cuda",  # ← Key point!
    )

    print(result["pixel_values"])
    print(result["pixel_values"].cpu())
    result = processor(
        text=[text],
        images=[image],
    )

    print(result["pixel_values"])
    # 4. Move to CPU
    pixel_values = result["pixel_values"].cpu()
    print(pixel_values)
    # 5. Compute hash
    feature_hash = hash_feature(pixel_values)
    pad_value = feature_hash % (1 << 30)
    
    return feature_hash, pad_value
```

**Key Points:**
- This code example uses the `Qwen3-VL-2B-Instruct` model
- If switching to other models, the preprocessing pipeline may differ, and **the same collision results may not be reproducible**
- The preprocessing pipeline must be exactly consistent with the target model for hash computation

### 1.3 Precision of Preprocessing Pipeline

The collision script must precisely simulate the model's preprocessing pipeline, including:
- Image resizing algorithms
- Normalization methods (typically mapping pixel values from [0, 255] to [-1, 1])
- Patch division methods (patch size, merge strategy, etc.)
- Tensor rearrangement and flattening order

## 2. GPU Resize Algorithm and Fixed Size

### 2.1 Differences Between GPU Resize and PIL

In frameworks like SGLang, image preprocessing is typically performed on the GPU. **The resize algorithm on GPU differs from PIL's (Python Imaging Library) resize algorithm**, which leads to:

- Different pixel interpolation methods
- Different boundary handling approaches
- Floating-point precision differences

These differences introduce errors in the preprocessed tensors, making collision computations based on PIL resize unreproducible on GPU.

### 2.2 Fixed Size Strategy

To **save computational costs** and avoid issues caused by resize algorithm differences, this script adopts the following strategy:

- **Fixed image size of 448×448 pixels**
- Directly use fixed-size images, avoiding resize operations
- Ensure consistency of the preprocessing pipeline

In the code, the size constants are defined as follows:

```python
H, W, C = 448, 448, 3  # Height, width, channels
NUM_PIXELS = H * W     # Total pixels: 200,704
```

## 3. System Resource Requirements

### 3.1 Memory Requirements

This script requires **220GB+ of memory**, primarily due to:

1. **Rainbow table storage**: Need to store a large number (2^32 level) of hash values and seed pairs
2. **Parallel processing**: Multiple worker processes process data simultaneously, each requiring independent memory space
3. **Sorting operations**: Sorting large-scale arrays requires additional temporary memory
4. **Batch processing cache**: Multiple batches of data exist in memory simultaneously

### 3.2 CPU Core Count

It is recommended to use **multi-core CPUs with 100+ cores** to fully utilize parallel computing capabilities:

- Multi-process parallel hash generation
- Parallel sorting and matching operations
- Fully utilize multi-core architecture to improve search speed

The code automatically detects available cores:

```python
self.num_workers = num_workers if num_workers else cpu_count()
```

## 4. Core Optimization Algorithms Explained

### 4.1 NumPy Tensor Operation Simulation and Memory Layout

#### 4.1.1 Simplified Data Type Conversion Pipeline

The script uses NumPy operations to precisely simulate AutoProcessor's complex tensor operations and memory layout, but simplifies the data type conversion pipeline:

**AutoProcessor's Original Pipeline:**
```
PIL (uint8) -> Numpy (float64) -> Math (float64) -> Tensor (float32) -> (Optional BF16 conversion)
```

**Script's Optimized Pipeline:**
```
PIL (uint8) -> Numpy (float64) -> Math (float64) -> Tensor (float32)
```

In the `_prepare_data` function:

```python
def _prepare_data(self, img_arr, clean_all_vars=True):
    # 1. Normalization: uint8 [0, 255] -> float64 [0.0, 1.0]
    hw3 = img_arr.astype(np.float64) / 255.0
    
    # 2. Standardization: float64 [0.0, 1.0] -> float64 [-1.0, 1.0]
    hw3 = (hw3 - 0.5) / 0.5
    
    # 3. Convert to float32 (simulating tensor's final type)
    full_floats = hw3.astype(np.float32)
    
    # 4. Simulate complex tensor reshape and transpose operations
    x = np.transpose(full_floats, (2, 0, 1))[None, None, :, :, :]
    x = np.concatenate([x, x[:, -1:]], axis=1)
    # ... complex reshape and transpose operations
    flat = x.reshape(-1)
    
    # 5. Separate prefix and suffix
    prefix = flat[:PREFIX_LEN].copy()
    suffix = flat[PREFIX_LEN:].copy()
    # ...
```

**Optimization Points:**
- **Avoid BF16 conversion**: Skips the optional bfloat16 conversion, directly uses float32, simplifying the pipeline
- **Precise memory layout simulation**: Through NumPy's `transpose`, `reshape`, `concatenate` operations, precisely reproduces the tensor's memory layout
- **Maintain numerical precision**: Uses float64 during computation, converts to float32 at the end, ensuring numerical precision
- **No GPU required**: Completely uses NumPy operations on CPU, avoiding GPU memory transfer overhead

#### 4.1.2 NumPy Implementation of Complex Tensor Operations

The script uses pure NumPy operations to implement complex tensor transformations in model preprocessing:

```python
# Simulate model's patch division and rearrangement
x = x.reshape(b, t // TEMPORAL, TEMPORAL, c, h // PATCH_SIZE // MERGE, MERGE,
              PATCH_SIZE, w // PATCH_SIZE // MERGE, MERGE, PATCH_SIZE)
x = np.transpose(x, (0, 1, 4, 7, 5, 8, 3, 2, 6, 9))
flat = x.reshape(-1)
```

These operations ensure:
- **Memory layout consistency**: Completely consistent with the model's actual processed memory layout
- **Hash value accuracy**: Computing hashes based on the same memory layout ensures collision validity
- **Computational efficiency**: NumPy's vectorized operations are much faster than element-by-element processing

### 4.2 Pixel-to-Flat Position Mapping Table

#### 4.2.1 Mapping Table Construction

The script first builds a **pixel position to flattened position mapping table** to quickly locate each pixel's position in the preprocessed flattened array:

```python
def build_pixel_to_flat_positions():
    # Simulate model's preprocessing pipeline
    # 1. Create pixel index matrix
    idx = np.arange(NUM_PIXELS, dtype=np.int32).reshape(H, W)
    frame3 = np.stack([idx] * C, axis=-1)
    
    # 2. Transpose and rearrange (simulating model's processing)
    x = np.transpose(frame3, (2, 0, 1))
    x = x[None, None, :, :, :]
    x = np.concatenate([x, x[:, -1:]], axis=1)
    
    # 3. Patch division and rearrangement
    x = x.reshape(b, t // TEMPORAL, TEMPORAL, c, h // PATCH_SIZE // MERGE, MERGE,
                  PATCH_SIZE, w // PATCH_SIZE // MERGE, MERGE, PATCH_SIZE)
    x = np.transpose(x, (0, 1, 4, 7, 5, 8, 3, 2, 6, 9))
    flat_idx = x.reshape(-1)
    
    # 4. Build mapping table (each pixel may appear in multiple positions)
    pixel_pos = np.empty((NUM_PIXELS, 6), dtype=np.int32)
    # ... record all positions where each pixel appears
    return pixel_pos, flat_len
```

**Optimization Points:**
- Pre-compute mapping relationships, avoiding repeated computation at runtime
- Support multiple positions for each pixel in the flattened array (due to patch overlap, etc.)

#### 4.2.2 Tail Pixel Selection

The script selects **pixels that appear last** as variable pixels (for collision search):

```python
def get_tail_config(worker_bits=32, extra_bits=8):
    # Select the last total_bits pixels
    min_pos = PIXEL_TO_FLAT.min(axis=1)
    all_var_pixels = np.argsort(min_pos)[-total_bits:]
    
    # Allocate to Worker (32 bits) and Bank (extension bits)
    worker_pixels = all_var_pixels[:worker_bits]
    bank_pixels = all_var_pixels[worker_bits:]
    # ...
```

**Optimization Points:**
- Selecting tail pixels ensures modifications don't affect the prefix part
- Separating Worker bits and Bank bits enables a two-level search strategy

### 4.3 Incremental Update Optimization

#### 4.3.1 Bit Flipping Strategy

In worker tasks, **incremental updates** are used instead of rebuilding the entire array each time:

```python
def _worker_task(args):
    # ...
    current_val = 0
    
    for i in range(count):
        seed = int(res_seeds[i])
        delta = current_val ^ seed  # Calculate changed bits
        
        if delta:
            mask = 1
            for bit_idx in range(32):
                if delta & mask:  # Only update changed bits
                    val = pos_one if (seed & mask) else neg_one
                    p = pixel_offsets[bit_idx]
                    # Only update these 6 positions (each pixel's positions in flattened array)
                    suffix_arr[p[0]] = val
                    suffix_arr[p[1]] = val
                    # ...
                mask <<= 1
            current_val = seed
        # ...
```

**Optimization Points:**
- **Only update changed bits**: Calculate which bits changed through `delta = current_val ^ seed`
- **Avoid repeated computation**: If seed values are consecutive, most bits remain unchanged, only a few bits need updating
- **Reduce memory writes**: Only modify necessary array elements

#### 4.3.2 Performance Improvement

This optimization is particularly effective for consecutive seed values:
- If seed changes from `0x00000000` to `0x00000001`, only 1 bit needs updating
- If seed changes from `0x0000000F` to `0x00000010`, only 5 bits need updating
- Compared to rebuilding the entire array each time, performance improvement is significant

### 4.4 SHA256 Relaying Optimization

#### 4.4.1 Prefix Hash Precomputation

This is **one of the most important performance optimizations** in the script. Since the prefix part remains unchanged throughout the search process, the script uses SHA256 relaying technology to **compute the prefix hash only once, then only update the suffix part in each iteration**:

```python
def _worker_task(args):
    prefix_bytes, suffix_bytes, start_seed, count, worker_id, progress_dict = args
    
    suffix_arr = np.frombuffer(suffix_bytes, dtype=np.float32).copy()
    suffix_u8 = suffix_arr.view(np.uint8)
    
    # Key optimization: compute prefix hash only once
    sha_base = hashlib.sha256(prefix_bytes)
    
    for i in range(count):
        # ... update suffix_arr ...
        
        # Only update suffix part each time, instead of recomputing entire hash
        sha = sha_base.copy()  # Copy precomputed prefix hash state
        sha.update(suffix_u8)  # Only update suffix part
        digest = sha.digest()
        res_hashes[i] = int.from_bytes(digest[:8], 'big')
```

**Optimization Principle:**

SHA256 is an iterative hash function whose internal state can be saved and restored. The script leverages this property:

1. **Precompute prefix hash**: `sha_base = hashlib.sha256(prefix_bytes)` computes the hash state of the prefix part
2. **Copy state**: `sha = sha_base.copy()` copies this state (instead of recomputing)
3. **Incremental update**: `sha.update(suffix_u8)` only updates the suffix part

#### 4.4.2 Performance Improvement Analysis

Assuming prefix length is `PREFIX_LEN`, suffix length is `SUFFIX_LEN`, and total length is `TOTAL_LEN = PREFIX_LEN + SUFFIX_LEN`:

**Traditional Method (full computation each time):**
- Each hash computation needs to process `TOTAL_LEN` bytes
- For 2^32 iterations, total computation: `2^32 × TOTAL_LEN` bytes

**SHA256 Relaying Optimization:**
- Prefix hash computed only once: `1 × PREFIX_LEN` bytes
- Each iteration only updates suffix: `2^32 × SUFFIX_LEN` bytes
- Total computation: `PREFIX_LEN + 2^32 × SUFFIX_LEN` bytes

**Performance Improvement:**
```
Computation saved = 2^32 × PREFIX_LEN - PREFIX_LEN
                  ≈ 2^32 × PREFIX_LEN (when PREFIX_LEN >> 1)
```

In practical scenarios, this provides **hundreds of times speedup**.

#### 4.4.3 Memory View Optimization

The code uses NumPy memory views to avoid data copying:

```python
suffix_u8 = suffix_arr.view(np.uint8)  # Create uint8 view, no data copying
sha.update(suffix_u8)  # Directly use view to update hash
```

**Optimization Points:**
- **Zero-copy**: `view()` operation doesn't copy data, only changes data interpretation
- **Memory efficiency**: Avoids memory overhead of converting float32 array to uint8 array
- **Type conversion**: NumPy automatically handles byte-level conversion from float32 to uint8

### 4.5 Multi-process Parallel Processing

#### 4.5.1 Process Pool Management

Uses Python's `multiprocessing.Pool` to implement multi-process parallelism:

```python
with Pool(self.num_workers) as pool:
    # Phase A: Generate rainbow table for image A
    tasks_A = [(prefix_A, suffix_A, i*chunk_size_A, chunk_size_A, i, prog_A) 
               for i in range(self.num_workers)]
    async_res = pool.map_async(_worker_task, tasks_A)
    results_A = async_res.get()
```

**Optimization Points:**
- **Process pool reuse**: Avoids overhead of frequently creating and destroying processes
- **Task chunking**: Divides large tasks into multiple small tasks, distributed to different processes
- **Asynchronous execution**: Uses `map_async` for non-blocking execution

#### 4.5.2 Load Balancing

Each worker process handles an equal number of samples:

```python
chunk_size_A = total_samples // self.num_workers
tasks_A = [(prefix_A, suffix_A, i*chunk_size_A, chunk_size_A, i, prog_A) 
           for i in range(self.num_workers)]
```

### 4.6 PyTorch Accelerated Sorting

#### 4.6.1 Conditional PyTorch Usage

The script detects if PyTorch is installed and uses its optimized sorting algorithm if available:

```python
if HAS_TORCH:
    th_hashes = torch.from_numpy(hashes_A.view(np.int64))
    sorted_val, sorted_idx = torch.sort(th_hashes, stable=False)
    seeds_A_sorted = seeds_A[sorted_idx.numpy()]
    hashes_A_sorted = sorted_val.numpy()
else:
    sort_idx = np.argsort(hashes_A)
    hashes_A_sorted = hashes_A[sort_idx]
    seeds_A_sorted = seeds_A[sort_idx]
```

**Optimization Points:**
- **Hardware acceleration**: PyTorch can utilize GPU or optimized CPU instruction sets
- **Memory efficiency**: PyTorch's sorting algorithm is highly optimized
- **Backward compatibility**: Falls back to NumPy sorting if PyTorch is not available

#### 4.6.2 Performance Comparison

The code includes a benchmark function comparing NumPy and PyTorch sorting performance:

```python
def benchmark_search_speed():
    # Test sorting performance for 50M and 5M elements
    # PyTorch is typically 2-5x faster than NumPy
```

### 4.7 Bank Mechanism for Extended Search Range

#### 4.7.1 Two-Level Search Strategy

The script adopts a **two-level search strategy** to extend the search range:

1. **Worker bits (32 bits)**: Each worker process internally quickly searches 2^32 combinations
2. **Bank bits (extension bits)**: External loop traverses additional bits, further extending search space

```python
def run_distributed(self, img_path_A, img_path_B, total_samples=1_000_000, 
                   num_batches=10, bank_bits=0):
    # Phase A: Generate rainbow table for image A (only using 32-bit Worker bits)
    # ...
    
    # Phase B: Bank loop (extended search)
    num_banks = 1 << bank_bits
    for bank_val in range(num_banks):
        suffix_B_current = self._apply_bank_val(suffix_B_base, bank_val)
        # For each Bank value, search for collisions in image B
        # ...
```

**Optimization Points:**
- **Search space extension**: From 2^32 to 2^(32+bank_bits)
- **Memory efficiency**: Doesn't need to store rainbow tables for all Bank values simultaneously
- **Flexible configuration**: Can control extension range through `bank_bits` parameter

#### 4.7.2 Bank Value Application

Bank values are applied by modifying additional pixel bits:

```python
def _apply_bank_val(self, suffix_bytes, bank_val):
    """Apply Bank bit settings (flip pixel 33+)"""
    suffix_arr = np.frombuffer(suffix_bytes, dtype=np.float32).copy()
    mask = 1
    for i in range(len(BANK_PIXELS)):
        p = BANK_TO_SUFFIX[i]
        val = POS_ONE if (bank_val & mask) else NEG_ONE
        # Update 6 positions
        suffix_arr[p[0]] = val
        # ...
        mask <<= 1
    return suffix_arr.tobytes()
```

### 4.8 Batch Processing

#### 4.8.1 Memory Management

To avoid memory overflow from loading too much data at once, the script uses a **batching strategy**:

```python
samples_per_batch = total_samples // num_batches
chunk_size_B = samples_per_batch // self.num_workers

for batch_idx in range(num_batches):
    batch_start = batch_idx * samples_per_batch
    # Process current batch
    # ...
    # Release memory promptly
    del seeds_B_raw, hashes_B_raw, ...
    gc.collect()
```

**Optimization Points:**
- **Memory control**: Immediately releases memory after each batch is processed
- **Configurability**: Controls batch size through `num_batches` parameter
- **Garbage collection**: Explicitly calls `gc.collect()` to ensure timely memory release

### 4.9 Parallel Matching Algorithm

#### 4.9.1 Blocked Matching

When finding collisions, large arrays are divided into multiple blocks for parallel matching:

```python
# Divide array A into num_blocks blocks
num_blocks = self.num_workers
block_size_A = len_A // num_blocks
A_bounds_idx = [i * block_size_A for i in range(num_blocks)] + [len_A]

# Use boundary values to split array B
A_boundary_vals = hashes_A_sorted[A_bounds_idx[1:-1]]
B_split_indices = np.searchsorted(hashes_B_sorted, A_boundary_vals)
B_bounds_idx = [0] + B_split_indices.tolist() + [len(hashes_B_sorted)]

# Create matching tasks for each block
for i in range(num_blocks):
    match_tasks.append({
        'A_view': hashes_A_sorted[start_A:end_A],
        'B_view': hashes_B_sorted[start_B:end_B],
        # ...
    })
```

#### 4.9.2 Binary Search Optimization

Uses `np.searchsorted` for efficient binary search:

```python
def _core_matcher(task):
    a_chunk = task['A_view']
    b_chunk = task['B_view']
    # For each value in B, search in A
    idx_local = np.searchsorted(a_chunk, b_chunk)
    idx_local[idx_local == len(a_chunk)] = 0
    # Check for matches
    match_mask = (a_chunk[idx_local] == b_chunk)
    hits = np.where(match_mask)[0]
    # ...
```

**Optimization Points:**
- **Time complexity**: O(n log m), where n is the size of B and m is the size of A
- **Parallel execution**: Multiple blocks match simultaneously
- **Memory locality**: Each task only processes part of the array, improving cache hit rate

### 4.10 Progress Monitoring and Performance Tracking

#### 4.10.1 Real-time Progress Display

The script uses shared dictionaries to implement cross-process progress monitoring:

```python
manager = Manager()
prog_A = manager.dict()

# Update progress in worker process
progress_dict[worker_id] = {
    'done': i, 'total': count, 'progress': progress * 100, 'eta': eta
}

# Display progress in main process
_monitor_progress(prog_A, self.num_workers, "Phase A Gen")
```

**Optimization Points:**
- **Real-time feedback**: Users can understand search progress
- **ETA estimation**: Estimates remaining time based on current speed
- **Non-blocking**: Uses asynchronous updates, doesn't affect main computation flow

## 5. Algorithm Flow Summary

### 5.1 Overall Flow

1. **Initialization Phase**
   - Build pixel position mapping table
   - Select variable pixels (Worker bits and Bank bits)
   - Initialize multi-process pool

2. **Phase A: Generate Rainbow Table**
   - Load image A
   - Multi-process parallel generation of 2^32 hash values
   - Use PyTorch to accelerate sorting
   - Store sorted hash values and seed pairs

3. **Phase B: Search for Collisions**
   - For each Bank value (if enabled):
     - Load image B and apply Bank value
     - Batch processing, each batch generates hash values in parallel
     - Sort results of each batch
     - Parallel matching with Phase A's rainbow table
     - Save image pairs when collisions are found

4. **Result Output**
   - Save collision image pairs to `collisions/` directory
   - Filenames include hash values for easy verification

### 5.2 Performance Optimization Summary

| Optimization Technique | Performance Gain | Description |
|---------|---------|------|
| NumPy Tensor Simulation | Avoid GPU transfer | Pure CPU implementation, precise memory layout simulation |
| SHA256 Relaying | Hundreds of times | Prefix hash computed once, only suffix updated each time |
| Incremental Updates | 10-100x | Only update changed bits, avoid rebuilding entire array |
| Multi-process Parallelism | N× (N=core count) | Fully utilize multi-core CPU |
| PyTorch Sorting | 2-5x | Hardware-accelerated sorting algorithm |
| Bank Mechanism | 2^bank_bits × | Extend search space |
| Batch Processing | Memory efficiency | Avoid memory overflow |
| Parallel Matching | N× (N=core count) | Multiple blocks match simultaneously |

## 6. Usage Example

```python
searcher = DistributedCollisionSearcher()

# Verify hash value of specific image
searcher.verify_specific_image("hello3.png", 14699951643692545339)

# Run collision search
searcher.run_distributed(
    img_path_A="hello3.png",
    img_path_B="safe1.png",
    total_samples=2**32,      # Search 2^32 combinations
    num_batches=20,            # Divide into 20 batches
    bank_bits=3                # Use 3 Bank bits (extend search space by 8×)
)
```

## 7. Notes

1. **Model Dependency**: This script is optimized for specific preprocessing pipelines; switching models may require adjustments
2. **Memory Requirements**: Ensure sufficient memory (220GB+)
3. **CPU Core Count**: Recommend using CPUs with 100+ cores for optimal performance
4. **Image Size**: Must use fixed-size images of 448×448 pixels
5. **GPU Resize Differences**: Note the differences between GPU and CPU resize algorithms

## 8. Conclusion

This collision script achieves efficient hash collision search through a combination of multiple optimization techniques:

- **Core Algorithm Optimizations**:
  - **SHA256 Relaying**: Prefix hash computed once, only suffix updated each time, providing hundreds of times speedup
  - **NumPy Tensor Simulation**: Precisely simulates model preprocessing pipeline, avoids GPU transfer, maintains memory layout consistency
  - **Incremental Updates**: Only updates changed pixel bits, avoids rebuilding entire array
- **Parallel Computing**: Multi-process parallel processing, parallel matching
- **Hardware Utilization**: Multi-core CPU, PyTorch-accelerated sorting
- **Memory Management**: Batch processing, timely release, blocked matching
- **Search Strategy**: Two-level search (Worker + Bank) extends search space

These optimizations enable the script to find collisions within reasonable time while maintaining controllable memory usage. Among them, **SHA256 relaying optimization** and **NumPy tensor operation simulation** are the two most important performance improvement points, significantly optimizing the script's performance from both computational efficiency and implementation approach perspectives.

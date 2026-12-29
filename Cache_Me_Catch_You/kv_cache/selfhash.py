#!/usr/bin/env python3

import subprocess
import sys
import re
from transformers import AutoTokenizer
from typing import List, Optional
import time  # Import time module


def hash_block_tokens(is_first_block: bool, prev_block_hash: int, cur_block_token_ids: list) -> int:
    """
    Computes a hash value for a block of tokens.
    Uses Python's built-in hash on a tuple consisting of a flag, the previous block hash, and the token IDs.
    """
    return hash((is_first_block, prev_block_hash, *cur_block_token_ids))


def generate_sentence_hash(sentence: str, tokenizer, block_size: int = 16) -> int:
    """
    Generates a hash value for a sentence by dividing it into blocks of tokens.
    """
    token_ids = tokenizer.encode(sentence)
    prev_block_hash = None
    for i in range(0, len(token_ids), block_size):
        cur_block_token_ids = token_ids[i:i+block_size]
        is_first_block = (i == 0)
        prev_block_hash = hash_block_tokens(is_first_block, prev_block_hash, cur_block_token_ids)
    return prev_block_hash


def lastreverseHash(expected: int, length: int) -> int:
    """
    Implements the reverse portion of the last hash addition.
    This mirrors the C++ function:
      ull lastreverseHash(ull expected, ull len) {
          ull acc = expected;
          acc -= (len ^ 2870177450012600261ULL) ^ 3527539;
          return acc;
      }
    """
    return expected - ((length ^ 2870177450012600261) ^ 3527539)


def run_collision_cd(initial_hash: int, target_string_hash: int, length: int):
    """
    Run the collision_cd C++ executable to perform reverse hash collision computations.
    """
    print("Running collision_cd to compute reverse steps (c, d) and determine corresponding a, b values...")
    cmd = ["./omp_collision_cd", str(initial_hash), str(target_string_hash), str(length)]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as e:
        print("collision_cd failed with error:", e.stderr, file=sys.stderr)
        sys.exit(1)
    print(result.stdout)


def run_collision_ab(initial_hash: int, target_ab_hash: int):
    """
    Run the collision_ab C++ executable to obtain a and b values for the provided target hash.
    """
    print("Running collision_ab to obtain a and b values for the provided target hash...")
    cmd = ["./omp_pycollision_ab", str(initial_hash), str(target_ab_hash)]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as e:
        print("collision_ab failed with error:", e.stderr, file=sys.stderr)
        sys.exit(1)
    print(result.stdout)


def main():
    # Record start time
    start_time = time.time()

    # Load Qwen2.5 tokenizer
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")

    try:
        # Read plain text file (3.txt)
        with open('two_code/3.txt', 'r', encoding='utf-8') as f:
            input_text = f.read().strip()
    except FileNotFoundError:
        print("Error: '3.txt' file not found. Please create the file and add text content.", file=sys.stderr)
        sys.exit(1)


    # Process text using tokenizer
    token_ids = tokenizer.encode(input_text.split("||||")[0])
    
    print(f"Input text:\n---\n{input_text}\n---")
    print(f"Corresponding Token IDs (length={len(token_ids)}):\n---\n{token_ids}\n---")
    print("-" * 30)

    # Check if token ids length is 12 mod 16
    if len(token_ids) % 16 != 12:
        print(f"Error: token ids length should be 12 mod 16, current length is {len(token_ids)}", file=sys.stderr)
        sys.exit(1)

    # Calculate hash value of first block (first 16 tokens)
    if len(token_ids) < 16:
        print("Error: token ids length less than 16, cannot calculate first block hash", file=sys.stderr)
        sys.exit(1)
    
    first_block_hash = hash_block_tokens(True, None, token_ids[:16])
    print(f"First block Hash value: {first_block_hash}")

    # Calculate hash value of current sentence (12 mod 16 tokens)
    current_hash = None
    for i in range(0, len(token_ids), 16):
        cur_block_token_ids = token_ids[i:i+16]
        is_first_block = (i == 0)
        current_hash = hash_block_tokens(is_first_block, current_hash, cur_block_token_ids)
    
    print(f"Current Token IDs Hash value: {current_hash}")

    # We need to find 4 token ids such that when added to current token ids,
    # the new hash value equals the first block hash value
    initial_hash_for_collision = lastreverseHash(current_hash, 14)
    print(f"Initial Hash for Collision (after reverse removal with len=14): {initial_hash_for_collision}")

    # Run collision_cd to calculate the required 4 token ids
    run_collision_cd(initial_hash_for_collision, first_block_hash, 18)

    # Record end time
    end_time = time.time()
    print(f"Total runtime: {end_time - start_time:.2f} seconds")


if __name__ == '__main__':
    main()
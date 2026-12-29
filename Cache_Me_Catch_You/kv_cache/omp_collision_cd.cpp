#include <iostream>
#include <ctime>
#include <cstdlib>
#include <unordered_set>
#include <vector>      // Need vector to manage thread-local sets
#include <omp.h>       // OpenMP header

typedef unsigned long long ull;


// Corresponding reverse function, compute the inverse of the last step
ull lastreverseHash(ull expected, ull len) {
    ull acc = expected;
    acc -= (len ^ 2870177450012600261ULL) ^ 3527539;
    return acc;
}

// Reverse state function
ull statereversehash(ull acc, ull i) {
    acc *= 614540362697595703ULL;
    acc = (acc & 0x7FFFFFFFFFULL) << 33 | (acc >> 31);
    acc -= i * 14029467366897019727ULL;
    return acc;
}

// Forward hash function, same as in collision_ab.cpp
ull abchash(ull acc, ull abc) {
    acc += abc * 14029467366897019727ULL;
    acc = ((acc << 31) | (acc >> 33));
    acc *= 11400714785074694791ULL;
    return acc;
}

int main(int argc, char* argv[]) {
    if (argc < 4) {
        std::cerr << " Usage " << argv[0] << " <initial_hash> <target_string_hash> <length>" << std::endl;
        return 1;
    }
    
    ull initial_hash = std::strtoull(argv[1], nullptr, 10);
    ull target_string_hash = std::strtoull(argv[2], nullptr, 10);
    ull len = std::strtoull(argv[3], nullptr, 10);

    // =======================================================================
    // Phase 1 Optimization: Use Thread-Local Storage to eliminate lock contention
    // =======================================================================
    std::cout << "Phase 1: Pre-calculating forward hashes (a, b) with local storage..." << std::endl;
    std::unordered_set<ull> abset;
    
    // Declare a vector to store each thread's private set
    std::vector<std::unordered_set<ull>> local_absets;

    #pragma omp parallel
    {
        // Use single directive to let one thread initialize vector size based on actual thread count
        #pragma omp single
        {
            local_absets.resize(omp_get_num_threads());
            std::cout << "Phase 1 running with " << omp_get_num_threads() << " threads." << std::endl;
        }

        // Use omp for directive to distribute loop within the parallel region
        #pragma omp for schedule(dynamic)
        for (ull a = 1ULL << 8; a < 1ULL << 15; ++a) {
            ull ahash = abchash(initial_hash, a);
            int tid = omp_get_thread_num(); // Get current thread ID

            for (ull b = 1ULL << 8; b < 1ULL << 16; ++b) {
                ull bhash = abchash(ahash, b);
                // Insert result into the corresponding thread's private set. No lock, no contention!
                local_absets[tid].insert(bhash);
            }
        }
    } // -- End of parallel region --

    // All parallel computation done, now serially merge all thread's private sets into the main set
    std::cout << "Phase 1 finished calculation. Merging results..." << std::endl;
    for (const auto& local_set : local_absets) {
        abset.insert(local_set.begin(), local_set.end());
    }
    std::cout << "Phase 1 finished merging. Set size: " << abset.size() << std::endl;


    // =======================================================================
    // Phases 2 and 3 remain unchanged, as their bottleneck is much smaller than the original phase 1
    // =======================================================================
    
    std::cout << "Phase 2: Searching for reverse hash (c, d)..." << std::endl;
    ull lhash = lastreverseHash(target_string_hash, len);
    bool found = false;
    ull found_c = 0, found_d = 0, found_l2hash = 0;

    #pragma omp parallel for schedule(dynamic)
    for (ull d = 1ULL << 8; d < 1ULL << 17; ++d) {
        if (found) continue; 
        
        ull l1hash = statereversehash(lhash, d);
        for (ull c = 1ULL << 8; c < 1ULL << 17; ++c) {
            if (found) break;

            ull l2hash = statereversehash(l1hash, c);
            if (abset.count(l2hash)) { // Read-only operation, thread-safe
                #pragma omp critical
                {
                    // Double-check to ensure only the first found result is recorded
                    if (!found) { 
                        found = true;
                        found_c = c;
                        found_d = d;
                        found_l2hash = l2hash;
                        std::cout << "Found reverse result: " << found_l2hash << "  c: " << c << "  d: " << d << std::endl;
                    }
                }
                break;
            }
        }
    }

    abset.clear(); // Free memory
    if (!found) {
        std::cout << "No matching reverse hash found." << std::endl;
        return 1;
    }

    std::cout << "Phase 3: Finding corresponding (a, b)..." << std::endl;
    #pragma omp parallel for schedule(dynamic)
    for (ull a = 1ULL << 8; a < 1ULL << 15; ++a) {
        ull ahash = abchash(initial_hash, a);
        for (ull b = 1ULL << 8; b < 1ULL << 16; ++b) {
            ull bhash = abchash(ahash, b);
            if (bhash == found_l2hash) {
                #pragma omp critical
                {
                    std::cout << "Found pair -> a: " << a << " b: " << b << std::endl;
                }
            }
        }
    }
    std::cout << "Phase 3 finished." << std::endl;

    return 0;
}
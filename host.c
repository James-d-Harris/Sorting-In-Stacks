#include <dpu.h>
#include <dpu_log.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <inttypes.h>
#include <time.h>
#include <string.h>
#include <assert.h>
#include <omp.h>

#ifndef NR_DPUS
#define NR_DPUS 2546
#endif
#ifndef NR_TASKLETS
#define NR_TASKLETS 16
#endif
#ifndef MAX_ELEMS_PER_DPU
#define MAX_ELEMS_PER_DPU 16000
#endif

#ifndef DPU_EXE
#define DPU_EXE "./quicksort_dpu"
#endif

// Number of independent stacks to drive in parallel.
// Must divide TOTAL_RANKS exactly.
#ifndef NUM_SETS
#define NUM_SETS 8
#endif

#ifndef TOTAL_RANKS
#define TOTAL_RANKS 40
#endif

#ifndef MRAM_SYM
#define MRAM_SYM "MRAM_BASE"
#endif

#define SYM_MRAM_ARR "MRAM_ARR"
#define SYM_STATS    "STATS"


struct dpu_stats {
    uint32_t n_elems;
    uint32_t nr_tasklets;
    uint32_t cycles_sort;     // duration of sort region
    uint32_t cycles_total;    // timestamp at end (since perfcounter_config)
    uint32_t cycles_start;    // timestamp at start of sort region
};

typedef struct __attribute__((packed, aligned(8))) {
    uint32_t v;
    uint32_t pad;
} elem_t;

static inline uint64_t ns_diff(const struct timespec a, const struct timespec b) {
    return (uint64_t)(b.tv_sec - a.tv_sec) * 1000000000ull + (uint64_t)(b.tv_nsec - a.tv_nsec);
}

static inline uint64_t ts_to_ns(struct timespec t) {
    return ((uint64_t)t.tv_sec * 1000000000ull) + (uint64_t)t.tv_nsec;
}

// Sharding helpers
static void shard_even(uint32_t total, uint32_t parts, uint32_t idx, uint32_t *start_out, uint32_t *count_out) {
    uint32_t base = total / parts;
    uint32_t rem = total % parts;

    uint32_t count = base;
    if (idx < rem) {
        count = base + 1;
    }

    uint32_t start = idx * base + (idx < rem ? idx : rem);

    *start_out = start;
    *count_out = count;
}

static void fill_dpu_shards(uint32_t N_set, uint32_t nb_dpus, uint32_t *starts, uint32_t *counts) {
    uint32_t i = 0;
    for (i=0; i < nb_dpus; i++) {
        uint32_t s = 0;
        uint32_t c = 0;

        shard_even(N_set, nb_dpus, i, &s, &c);

        starts[i] = s;
        counts[i] = c;
    }
}


// ---- K-way merge for many sorted runs ----
struct heap_node {
    uint32_t value;
    uint32_t run_idx;
};

static void heap_swap(struct heap_node *a, struct heap_node *b) {
    struct heap_node tmp = *a;
    *a = *b;
    *b = tmp;
}

static void heap_sift_down(struct heap_node *heap, uint32_t heap_size, uint32_t i) {
    while (1) {
        uint32_t left  = 2u * i + 1u;
        uint32_t right = 2u * i + 2u;
        uint32_t smallest = i;

        if (left < heap_size) {
            if (heap[left].value < heap[smallest].value) {
                smallest = left;
            }
        }

        if (right < heap_size) {
            if (heap[right].value < heap[smallest].value) {
                smallest = right;
            }
        }

        if (smallest == i) {
            break;
        }

        heap_swap(&heap[i], &heap[smallest]);
        i = smallest;
    }
}

/**
 * Merge nb_runs sorted subarrays from base_ptr into a single sorted array in place.
 * Each run i has [starts[i], starts[i] + counts[i]) relative to base_ptr.
 * Returns 0 on success, -1 on OOM.
 */
static int merge_sorted_runs(uint32_t *base_ptr, uint32_t N_set, const uint32_t *starts, const uint32_t *counts, uint32_t nb_runs) {
    if (N_set <= 1u) {
        return 0;
    }

    uint32_t *tmp = (uint32_t *)malloc((size_t)N_set * sizeof(uint32_t));
    if (tmp == NULL) {
        fprintf(stderr, "[merge] OOM: tmp buffer of %u elems\n", N_set);
        return -1;
    }

    uint32_t *pos = (uint32_t *)calloc(nb_runs, sizeof(uint32_t));
    if (pos == NULL) {
        fprintf(stderr, "[merge] OOM: pos array of %u runs\n", nb_runs);
        free(tmp);
        return -1;
    }

    struct heap_node *heap = (struct heap_node *)malloc((size_t)nb_runs * sizeof(struct heap_node));
    if (heap == NULL) {
        fprintf(stderr, "[merge] OOM: heap of %u nodes\n", nb_runs);
        free(tmp);
        free(pos);
        return -1;
    }

    uint32_t heap_size = 0u;
    uint32_t i = 0u;
    for (i = 0u; i < nb_runs; i++) {
        if (counts[i] > 0u) {
            struct heap_node node;
            node.run_idx = i;
            node.value   = base_ptr[starts[i]];
            heap[heap_size] = node;
            heap_size += 1u;
        }
    }

    if (heap_size > 1u) {
        int32_t start = (int32_t)(heap_size / 2u) - 1;
        while (start >= 0) {
            heap_sift_down(heap, heap_size, (uint32_t)start);
            start -= 1;
        }
    }

    uint32_t out_idx = 0u;
    while (heap_size > 0u) {
        struct heap_node min = heap[0];
        tmp[out_idx] = min.value;
        out_idx += 1u;

        uint32_t r = min.run_idx;
        pos[r] += 1u;

        if (pos[r] < counts[r]) {
            uint32_t next_val = base_ptr[starts[r] + pos[r]];
            heap[0].value   = next_val;
            heap[0].run_idx = r;
            heap_sift_down(heap, heap_size, 0u);
        } else {
            heap_size -= 1u;
            if (heap_size > 0u) {
                heap[0] = heap[heap_size];
                heap_sift_down(heap, heap_size, 0u);
            }
        }
    }

    if (out_idx == N_set) {
        uint32_t j = 0u;
        for (j = 0u; j < N_set; j++) {
            base_ptr[j] = tmp[j];
        }
    } else {
        fprintf(stderr, "[merge] output size mismatch: wrote %u of %u\n", out_idx, N_set);
    }

    free(heap);
    free(pos);
    free(tmp);
    return 0;
}


int dpu_sort(uint32_t set_id, uint32_t *base_ptr, uint32_t N_set, uint64_t *alloc_start_ns, uint64_t *d2h_end_ns) {
    struct timespec t_alloc_s, t_alloc_e;
    struct timespec t_load_s, t_load_e;
    struct timespec t_h2d_s, t_h2d_e;
    struct timespec t_exec_s, t_exec_e;
    struct timespec t_d2h_s, t_d2h_e;


    clock_gettime(CLOCK_MONOTONIC, &t_alloc_s);
    if (alloc_start_ns != NULL) {
        *alloc_start_ns = ts_to_ns(t_alloc_s);
    }

    struct dpu_set_t set;
    dpu_error_t derr = dpu_alloc_ranks(TOTAL_RANKS / NUM_SETS, NULL, &set);
    if(derr != DPU_OK) {
        fprintf(stderr, "[Set %u] alloc_ranks failed: %s\n", set_id, dpu_error_to_string(derr));
        return 1;
    }

    uint32_t nb_dpus = 0;
    DPU_ASSERT(dpu_get_nr_dpus(set, &nb_dpus));
    if ( nb_dpus == 0 ) {
        fprintf(stderr, "No DPUs allocated.\n");
        return 1;
    }
    printf("%u DPUs allocated for DPU set %u.\n", nb_dpus, set_id);

    clock_gettime(CLOCK_MONOTONIC, &t_alloc_e);

    clock_gettime(CLOCK_MONOTONIC, &t_load_s);
    DPU_ASSERT(dpu_load(set, DPU_EXE, NULL));
    clock_gettime(CLOCK_MONOTONIC, &t_load_e);

    // Compute per-DPU shards
    uint32_t *starts = (uint32_t *)malloc(nb_dpus * sizeof(uint32_t));
    uint32_t *counts = (uint32_t *)malloc(nb_dpus * sizeof(uint32_t));
    if (starts == NULL || counts == NULL) {
        fprintf(stderr, "[Set %u] OOM allocating shard arrays.\n", set_id);
        if (starts) free(starts);
        if (counts) free(counts);
        DPU_ASSERT(dpu_free(set));
        return 1;
    }

    fill_dpu_shards(N_set, nb_dpus, starts, counts);

    uint32_t i = 0;
    for (i = 0; i < nb_dpus; i++) {
        if (counts[i] > MAX_ELEMS_PER_DPU) {
            fprintf(stderr, "[Set %u] Shard %u too large for MRAM (%u > %u)\n", set_id, i, counts[i], MAX_ELEMS_PER_DPU);
            free(starts);
            free(counts);
            DPU_ASSERT(dpu_free(set));
            return 1;
        }
    }

    // Compute max shard for uniform push size
    uint32_t max_cnt = 0;
    for (i = 0; i < nb_dpus; i++) {
        if (counts[i] > max_cnt) {
            max_cnt = counts[i];
        }
    }
    size_t max_bytes = (size_t)max_cnt * sizeof(elem_t);

    // Stage per-DPU H2D buffers and STATS blocks
    elem_t **h2d_bufs = (elem_t **)calloc(nb_dpus, sizeof(elem_t *));
    struct dpu_stats *h2d_stats = (struct dpu_stats *)calloc(nb_dpus, sizeof(struct dpu_stats));
    if (h2d_bufs == NULL || h2d_stats == NULL) {
        fprintf(stderr, "[Set %u] OOM: staging arrays.\n", set_id);
        free(starts);
        free(counts);
        if (h2d_bufs) free(h2d_bufs);
        if (h2d_stats) free(h2d_stats);
        DPU_ASSERT(dpu_free(set));
        return 1;
    }

    uint32_t d = 0;
    for (d = 0; d < nb_dpus; d++) {
        if (max_bytes > 0) {
            h2d_bufs[d] = (elem_t *)aligned_alloc(8, max_bytes);
            if (h2d_bufs[d] == NULL) {
                fprintf(stderr, "[Set %u] OOM: h2d_bufs[%u]\n", set_id, d);
                // cleanup below
                break;
            }

            // Pack the shard for this DPU; any tail beyond counts[d] is left as don't-care
            uint32_t cnt = counts[d];

            uint32_t k = 0;
            for (k = 0; k < cnt; k++) {
                h2d_bufs[d][k].v   = base_ptr[starts[d] + k];
                h2d_bufs[d][k].pad = 0u;
            }
            for (; k < max_cnt; k++) {
                // Not strictly necessary; zeroing keeps things deterministic
                h2d_bufs[d][k].v   = 0u;
                h2d_bufs[d][k].pad = 0u;
            }
        }

        // Fill STATS as "args": set n_elems; optionally preset nr_tasklets
        h2d_stats[d].n_elems     = counts[d];
        h2d_stats[d].nr_tasklets = NR_TASKLETS;
        h2d_stats[d].cycles_sort = 0u;
        h2d_stats[d].cycles_total= 0u;
    }
    if (d != nb_dpus && max_bytes > 0) {
        // allocation failure path
        for (uint32_t t = 0; t < d; t++) {
            if (h2d_bufs[t]) free(h2d_bufs[t]);
        }
        free(h2d_bufs);
        free(h2d_stats);
        free(starts);
        free(counts);
        DPU_ASSERT(dpu_free(set));
        return 1;
    }


    clock_gettime(CLOCK_MONOTONIC, &t_h2d_s);

    if (max_bytes > 0) {
        struct dpu_set_t dpu;
        uint32_t idx = 0;

        DPU_FOREACH(set, dpu) {
            if (idx >= nb_dpus) {
                break;
            }

            DPU_ASSERT(dpu_prepare_xfer(dpu, h2d_bufs[idx]));
            idx += 1;
        }

        DPU_ASSERT(dpu_push_xfer(set, DPU_XFER_TO_DPU, SYM_MRAM_ARR, 0, max_bytes, DPU_XFER_DEFAULT));
    }

    {
        struct dpu_set_t dpu;
        uint32_t idx = 0;

        DPU_FOREACH(set, dpu) {
            if (idx >= nb_dpus) {
                break;
            }

            DPU_ASSERT(dpu_prepare_xfer(dpu, &h2d_stats[idx]));
            idx += 1;
        }

        DPU_ASSERT(dpu_push_xfer(set, DPU_XFER_TO_DPU, SYM_STATS, 0, sizeof(struct dpu_stats), DPU_XFER_DEFAULT));
    }

    clock_gettime(CLOCK_MONOTONIC, &t_h2d_e);


    clock_gettime(CLOCK_MONOTONIC, &t_exec_s);
    DPU_ASSERT(dpu_launch(set, DPU_SYNCHRONOUS));
    clock_gettime(CLOCK_MONOTONIC, &t_exec_e);


    clock_gettime(CLOCK_MONOTONIC, &t_d2h_s);

    elem_t **d2h_bufs = NULL;
    if (max_bytes > 0) {
        d2h_bufs = (elem_t **)calloc(nb_dpus, sizeof(elem_t *));
        if (d2h_bufs == NULL) {
            fprintf(stderr, "[Set %u] OOM: d2h_bufs.\n", set_id);
            // cleanup below
        } else {
            for (d = 0; d < nb_dpus; d++) {
                d2h_bufs[d] = (elem_t *)aligned_alloc(8, max_bytes);
                if (d2h_bufs[d] == NULL) {
                    fprintf(stderr, "[Set %u] OOM: d2h_bufs[%u]\n", set_id, d);
                    break;
                }
            }
            if (d != nb_dpus) {
                for (uint32_t t = 0; t < d; t++) {
                    if (d2h_bufs[t]) free(d2h_bufs[t]);
                }
                free(d2h_bufs);
                d2h_bufs = NULL;
            }
        }

        if (d2h_bufs != NULL) {
            struct dpu_set_t dpu;
            uint32_t idx = 0;

            DPU_FOREACH(set, dpu) {
                if (idx >= nb_dpus) {
                    break;
                }

                DPU_ASSERT(dpu_prepare_xfer(dpu, d2h_bufs[idx]));
                idx += 1;
            }

            DPU_ASSERT(dpu_push_xfer(set, DPU_XFER_FROM_DPU, SYM_MRAM_ARR, 0, max_bytes,  DPU_XFER_DEFAULT));
        }
    }

    struct dpu_stats *stats_out = (struct dpu_stats *)calloc(nb_dpus, sizeof(struct dpu_stats));
    if (stats_out == NULL) {
        fprintf(stderr, "[Set %u] OOM: stats_out.\n", set_id);
        // continue; not fatal for sorting result
    } else {
        struct dpu_set_t dpu;
        uint32_t idx = 0;

        DPU_FOREACH(set, dpu) {
            if (idx >= nb_dpus) {
                break;
            }

            DPU_ASSERT(dpu_prepare_xfer(dpu, &stats_out[idx]));
            idx += 1;
        }

        DPU_ASSERT(dpu_push_xfer(set, DPU_XFER_FROM_DPU, SYM_STATS, 0, sizeof(struct dpu_stats), DPU_XFER_DEFAULT));
    }

    // Unpack only the first counts[d] elements back into the original array
    if (d2h_bufs != NULL) {
        for (d = 0; d < nb_dpus; d++) {
            uint32_t cnt = counts[d];

            uint32_t k = 0;
            for (k = 0; k < cnt; k++) {
                base_ptr[starts[d] + k] = d2h_bufs[d][k].v;
            }
        }
    }

    // Merge all per-DPU runs into one sorted set slice
    {
        int mrc = merge_sorted_runs(base_ptr, N_set, starts, counts, nb_dpus);
        if (mrc != 0) {
            fprintf(stderr, "[Set %u] Merge failed (rc=%d)\n", set_id, mrc);
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &t_d2h_e);
    if (d2h_end_ns != NULL) {
        *d2h_end_ns = ts_to_ns(t_d2h_e);
    }

    // Cleanup
    if (h2d_bufs != NULL) {
        for (d = 0; d < nb_dpus; d++) {
            if (h2d_bufs[d] != NULL) {
                free(h2d_bufs[d]);
            }
        }
        free(h2d_bufs);
    }
    if (stats_out != NULL) {
        // Example aggregate print (optional)
        uint64_t min_c = UINT64_MAX;
        uint64_t max_c = 0;
        double   sum_c = 0.0;

        for (d = 0; d < nb_dpus; d++) {
            uint64_t c = stats_out[d].cycles_sort;

            if (c < min_c) {
                min_c = c;
            }
            if (c > max_c) {
                max_c = c;
            }
            sum_c += (double)c;
        }

        double avg_c = (nb_dpus > 0) ? (sum_c / (double)nb_dpus) : 0.0;
        printf("[Set %u] cycles_sort min=%" PRIu64 " avg=%.1f max=%" PRIu64 "\n",
               set_id, min_c, avg_c, max_c);

        free(stats_out);
    }

    free(starts);
    free(counts);
    free(h2d_stats);
    DPU_ASSERT(dpu_free(set));

    
    // Report per-set timings
    double ms_alloc = (double)ns_diff(t_alloc_s, t_alloc_e) / 1e6;
    double ms_load  = (double)ns_diff(t_load_s,  t_load_e)  / 1e6;
    double ms_h2d   = (double)ns_diff(t_h2d_s,   t_h2d_e)   / 1e6;
    double ms_exec  = (double)ns_diff(t_exec_s,  t_exec_e)  / 1e6;
    double ms_d2h   = (double)ns_diff(t_d2h_s,   t_d2h_e)   / 1e6;

    printf("[Set %u] ms alloc=%.3f, load=%.3f, H2D=%.3f, exec=%.3f, D2H=%.3f\n", set_id, ms_alloc, ms_load, ms_h2d, ms_exec, ms_d2h);

    return 0;
}

int main(int argc, char **argv) {

    if (TOTAL_RANKS % NUM_SETS != 0) {
        fprintf(stderr, "%d sets is not a factor of %d ranks!\n\n", NUM_SETS, TOTAL_RANKS);
        return 1;
    }

    // Total number of elems 
    uint32_t N = (argc >= 2) ? (uint32_t)strtoul(argv[1], NULL, 10) : (1u << 20);

    printf("Sorting N=%u across %u DPUs (NR_TASKLETS=%u), NUM_SETS=%d, TOTAL_RANKS=%d\n", N, NR_DPUS, (unsigned)NR_TASKLETS, NUM_SETS, TOTAL_RANKS);

    // Create the random set of numbers to be sorted
    uint32_t *input = (uint32_t *)malloc(sizeof(uint32_t) * N);
    if (!input) { 
        fprintf(stderr, "OOM\n"); 
        return 1; 
    }

    srand(0xC0FFEEu);
    for (uint32_t i = 0; i < N; i++) input[i] = (uint32_t)rand();

    // Timer for entire program, one for including overhead
    struct timespec t_all_s, t_all_e;
    clock_gettime(CLOCK_MONOTONIC, &t_all_s);

    
    int set_errors = 0;

    uint64_t global_alloc_min_ns = UINT64_MAX;
    uint64_t global_d2h_max_ns   = 0;


    #pragma omp parallel for reduction(+:set_errors) schedule(static)
    for (int s = 0; s < NUM_SETS; s++) {
        uint32_t set_start = 0, set_count = 0;
        shard_even(N, NUM_SETS, (uint32_t)s, &set_start, &set_count);

        uint32_t *set_base = &input[set_start];

        uint64_t alloc_ns = 0, d2h_ns = 0;
        int rc = dpu_sort((uint32_t)s, set_base, set_count, &alloc_ns, &d2h_ns);
        if (rc != 0) {
            set_errors += 1;
        }

        #pragma omp critical
        {
            if (alloc_ns < global_alloc_min_ns) {
                global_alloc_min_ns = alloc_ns;
            }
            if (d2h_ns > global_d2h_max_ns) {
                global_d2h_max_ns = d2h_ns;
            }
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &t_all_e);


    if (set_errors > 0) {
        fprintf(stderr, "One or more sets failed (%d errors).\n", set_errors);
        free(input);
        return 1;
    }

    int bad = 0;
    for (int s = 0; s < NUM_SETS; s++) {
        uint32_t set_start = 0;
        uint32_t set_count = 0;

        shard_even(N, NUM_SETS, (uint32_t)s, &set_start, &set_count);

        uint32_t j = 1;
        for (j = 1; j < set_count; j++) {
            uint32_t a = input[set_start + j - 1];
            uint32_t b = input[set_start + j];

            if (a > b) {
                bad = 1;
                break;
            }
        }
    }

    double ms_total = (double)ns_diff(t_all_s, t_all_e) / 1e6;

    printf("\n--- Host Summary ---\n");
    printf("Total wall time (ms): %.3f\n", ms_total);
    printf("Per-set execution ran %s.\n", (set_errors == 0) ? "successfully" : "with errors");
    printf("Intra-set sorted check: %s\n", (bad == 0) ? "OK" : "FAILED");

    if (global_d2h_max_ns >= global_alloc_min_ns) {
        uint64_t window_ns = global_d2h_max_ns - global_alloc_min_ns;
        printf("[Global] DPU host window (alloc → last D2H): %.3f ms\n", window_ns / 1e6);
    } else {
        // very unlikely unless clocks moved backwards
        printf("[Global] DPU host window unavailable (timestamps out of order)\n");
    }


    free(input);
    return (bad || set_errors) ? 1 : 0;
}

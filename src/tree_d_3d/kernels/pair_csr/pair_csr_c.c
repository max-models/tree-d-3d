/* The C version of the `pair_csr` kernel: `pair_csr_pyccel.py` holds the reference and the
 * arguments. The same rows in the same order, counted and filled by all threads. */
#include "../host.h"

void pair_csr(int64_t *pairs, const int64_t *pairs_shape, int64_t count, int64_t mutual,
              int64_t *row_start, const int64_t *row_start_shape, int64_t *partner,
              const int64_t *partner_shape, int64_t *cursor, const int64_t *cursor_shape) {
    pair_rows(pairs, count, mutual != 0, row_start_shape[0] - 1, row_start, partner);
}

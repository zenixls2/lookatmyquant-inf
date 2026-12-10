#ifndef PACKED_ROW_PARALLEL_H
#define PACKED_ROW_PARALLEL_H

#include <stddef.h>

/* Synchronous independent row ranges; each callback owns its row scratch. */
typedef int (*packed_row_range)(void *context, size_t begin, size_t end, float *row);
int packed_rows_run(size_t rows, size_t width, float *scratch,
                    packed_row_range run, void *context);

#endif

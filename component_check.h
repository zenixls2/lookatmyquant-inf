#ifndef COMPONENT_CHECK_H
#define COMPONENT_CHECK_H
#include "checkpoint_store.h"

/* Validate row-bucket metadata associations, without decoding packed weights. */
int component_buckets_check(const checkpoint_part *part, size_t hidden);
/* Validate decoder sidecar associations for the row-group storage layout. */
int component_decoder_check(const checkpoint_part *part, size_t layer);
#endif

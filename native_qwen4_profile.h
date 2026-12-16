#pragma once

// Host elapsed time, including existing waits. No GPU timestamps or extra fences.
#ifndef NATIVE_QWEN4_PROFILE
#define NATIVE_QWEN4_PROFILE 0
#endif

#if NATIVE_QWEN4_PROFILE
#include <stdio.h>
#include <stdint.h>
#include <time.h>

typedef struct {
    uint64_t calls,ns;
} native_qwen4_timer;

static inline void native_qwen4_timer_add(native_qwen4_timer *timer,uint64_t start) {
    if (!start) return;
    timer->ns+=clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW)-start;
    ++timer->calls;
}

static inline void native_qwen4_timer_report(const native_qwen4_timer *timer,const char *stage) {
    if (timer->calls)
        fprintf(stderr,"qwen4_t1_profile stage=%s calls=%llu host_ns=%llu\n",
                stage,(unsigned long long)timer->calls,(unsigned long long)timer->ns);
}

#if defined(NATIVE_QWEN4_STANDALONE)
extern _Thread_local int native_qwen4_profile_decode;
#define Q4_RECORD native_qwen4_profile_decode
#else
#define Q4_RECORD 1
#endif
#define Q4_START(name,enabled) uint64_t name=(Q4_RECORD && (enabled))?clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW):0
#define Q4_END(name,timer) native_qwen4_timer_add(&(timer),name)
#define Q4_REPORT(s,stage) native_qwen4_timer_report(&(s)->stage,#stage)
#else
#define Q4_START(name,enabled) ((void)0)
#define Q4_END(name,timer) ((void)0)
#define Q4_REPORT(s,stage) ((void)0)
#endif

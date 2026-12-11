import copy
from pathlib import Path
import unittest

from compare_ssd_actual_query_ranked import compare


class ActualQueryRankedTests(unittest.TestCase):
    def fixture(self):
        a = dict.fromkeys((
            "context", "width", "prefill_width", "shared_loop_kv", "loop_passes",
            "kv_ssd_slots", "kv_ssd_sink_tokens", "kv_ssd_recent_pages",
            "kv_global_allocated_bytes", "kv_sliding_allocated_bytes",
            "kv_ssd_ring_allocated_bytes", "kv_ssd_staging_allocated_bytes",
            "kv_ssd_cpu_staging_allocated_bytes", "kv_ssd_index_allocated_bytes",
            "kv_ssd_archive_bytes", "kv_ssd_write_bytes"), 1)
        a.update(kv_ssd_resident_recent=0, kv_cold_allocated_bytes=0,
                 prompt_ids=[1], output_ids=[2, 3], windows=[], prefill_picks=[2],
                 mode="greedy", kernel_environment={}, ssd_actual_q_ranked=True,
                 benchmark_kind="actual-query-ranked-split", production_throughput_valid=False,
                 ssd_feature_prefetch=False, kv_ssd_read_bytes=8192, decode_seconds=1.,
                 wall_seconds=2., decode_tokens_per_second=1.,
                 ssd_ranked_profile=dict(enabled=1, visits=2, failures=0,
                                         selection_hash=123, payload_hash=456,
                                         archive_read_bytes=0,
                                         preload_joins_at_q=0, preload_inflight_at_q=0,
                                         preload_wait_at_q_seconds=0.,
                                         demand_read_bytes=8192, demand_hits=0, demand_misses=2),
                 ssd_feature_profile=dict(allocated_bytes=42, capture_bytes=8,
                                          hot_cache_bytes=16, top_pages=8, failures=0,
                                          diagnostic_read_bytes=0, extra_read_bytes=0,
                                          submitted=0, completed=0, predicted_rows=0))
        b = copy.deepcopy(a)
        b["ssd_feature_prefetch"] = True
        b["ssd_ranked_profile"].update(demand_read_bytes=4096, demand_hits=1,
                                        demand_misses=1, preload_joins_at_q=1)
        b["ssd_feature_profile"].update(extra_read_bytes=8192, submitted=1, completed=1,
                                         predicted_rows=1)
        b["kv_ssd_read_bytes"] = 12288
        return a, b

    def test_counts_preload_plus_demand(self):
        a, b = self.fixture()
        r = compare([a], [b])
        self.assertEqual(r["total_read_ratio"], 1.5)
        self.assertEqual(r["candidate"]["demand_hit_rate"], .5)
        self.assertTrue(r["actual_query_ranked_attention"])

    def test_streaming_requires_matched_zero_omission_and_complete_counters(self):
        a, b = self.fixture()
        for r in (a, b):
            r.update(ssd_adaptive_stream=True, ssd_omission_tolerance=0)
            r["ssd_ranked_profile"].update(streaming_enabled=1, stream_chunks=2,
                stream_pages=40, stream_allocated_bytes=4096)
        self.assertTrue(compare([a], [b])["adaptive_streaming"])
        for key in ("streaming_enabled", "stream_chunks", "stream_pages", "stream_allocated_bytes"):
            changed = copy.deepcopy(b)
            changed["ssd_ranked_profile"][key] += 1
            with self.assertRaises(ValueError):
                compare([a], [changed])
        for key, value in (("ssd_adaptive_stream", False), ("ssd_omission_tolerance", .001)):
            changed = copy.deepcopy(b)
            changed[key] = value
            with self.assertRaises(ValueError):
                compare([a], [changed])

    def test_streaming_native_lifetime_and_memory_fit_guards(self):
        source = Path(__file__).with_name("native_model_checkpoint.m").read_text()
        enable = source.split("int native_model_checkpoint_ssd_stream_enable(", 1)[1].split(
            "static int checkpoint_stream_ready(", 1)[0]
        self.assertLess(enable.index("if (!o->ssd_count) return 1"),
                        enable.index("native_ssd_adaptive_create("))
        self.assertIn("shared_buffer(o,sizes[i])", enable)
        callback = source.split("static int checkpoint_stream_ready(", 1)[1].split(
            "int native_model_checkpoint_ssd_ranked_ready(", 1)[0]
        for allocation in ("malloc(", "calloc(", "newBuffer", "shared_buffer("):
            self.assertNotIn(allocation, callback)
        self.assertIn("o->stream_upper,NULL,(uint32_t)pages,0", callback)
        self.assertLess(callback.index("[command waitUntilCompleted]"),
                        callback.index("native_ssd_adaptive_complete("))
        self.assertIn("@finally", callback)
        self.assertIn("h->streamed_attention_ready=0", callback)
        self.assertIn("h->streamed_attention_ready=1", callback)

    def test_reject_mismatch_contamination_and_missing_prediction(self):
        for key, value in (("output_ids", [3]), ("kv_ssd_staging_allocated_bytes", 2),
                           ("production_throughput_valid", True), ("kv_ssd_read_bytes", 4096)):
            a, b = self.fixture()
            b[key] = value
            with self.assertRaises(ValueError):
                compare([a], [b])
        for name, key in (("ssd_ranked_profile", "selection_hash"),
                          ("ssd_ranked_profile", "payload_hash"),
                          ("ssd_feature_profile", "predicted_rows")):
            a, b = self.fixture()
            b[name][key] = 0
            with self.assertRaises(ValueError):
                compare([a], [b])

    def test_native_demand_order_and_geometry_guards(self):
        source = Path(__file__).with_name("native_model_checkpoint.m").read_text()
        callback = source.split("int native_model_checkpoint_ssd_ranked_ready(", 1)[1].split(
            "static id<MTLBuffer> upload_tensor", 1)[0]
        self.assertLess(callback.index("checkpoint_feature_join("),
                        callback.index("native_ssd_slot_stats("))
        self.assertIn("visit->prepared_q_capture.contents", callback)
        self.assertIn("native_ssd_stage_run(o->ssd_stage", callback)
        self.assertIn("h->history=c", callback)
        self.assertNotIn("malloc(", callback)
        self.assertNotIn("shared_buffer(", callback)
        self.assertIn("(uint64_t)o->plan.rows*o->ssd_recent+1", source)
        split = source.split("int native_model_checkpoint_encode_split(", 1)[1].split(
            "int native_model_checkpoint_finish(", 1)[0]
        self.assertIn("} else if (!prepare_ssd(o,rows))", split)
        self.assertIn("ready!=native_model_checkpoint_ssd_ranked_ready", split)

    def test_memory_fit_has_no_feature_resources_or_continuations(self):
        a, b = self.fixture()
        for r in (a, b):
            for key in r:
                if key.startswith("kv_ssd_") and key not in (
                        "kv_ssd_sink_tokens", "kv_ssd_recent_pages"):
                    r[key] = 0
            r["split_contract_commands"] = 0
            for name in ("ssd_ranked_profile", "ssd_feature_profile"):
                r[name] = dict.fromkeys(r[name], 0)
        self.assertTrue(compare([a], [b], True)["memory_fit_noop"])
        b["ssd_feature_profile"]["allocated_bytes"] = 1
        with self.assertRaises(ValueError):
            compare([a], [b], True)
        b["ssd_feature_profile"]["allocated_bytes"] = 0
        b["split_contract_commands"] = 1
        with self.assertRaises(ValueError):
            compare([a], [b], True)


if __name__ == "__main__":
    unittest.main()

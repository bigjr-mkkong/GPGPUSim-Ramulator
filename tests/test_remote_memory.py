#!/usr/bin/env python3
"""CUDA-free tests of the production memory bridge; no decoder performance claims."""
import argparse
import csv
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
import sys

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM / "scripts"))
from generate_memory_configs import generate, setting
MANIFEST = (SIM / "tests/fixtures/remote-addresses.csv").read_text()


class RemoteMemoryTest(unittest.TestCase):
    build = None
    results = None

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="memory-agent-tests-")
        cls.build = cls.build or Path(cls.temporary.name) / "build"
        cls.results = cls.results or Path(cls.temporary.name) / "runs"
        cls.results.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(["make", "-C", str(SIM / "tests"), "-j4", f"BUILD={cls.build}"],
                                text=True, capture_output=True)
        (cls.results / "build.log").write_text(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def run_case(self, name, scenario="stream", count=1, size=128, partitions=6,
                 enabled="on", cap=1024, bw=24, rtt=1000, manifest=MANIFEST,
                 profile="hbm", extra="", success=True):
        directory = self.results / name
        directory.mkdir(exist_ok=False)
        if manifest is not None:
            (directory / "addresses.csv").write_text(manifest)
        template = "LPDDR5X-blade.cfg" if profile == "vlpddr" else "HBM3E-reference.cfg"
        config = (SIM / "Ramulator_configs" / template).read_text()
        if profile == "vlpddr":
            config = re.sub(r"(?m)^channels = .*", "channels = 76", config)
            config = config.replace("channels_per_blade = 2", "channels_per_blade = 4")
        else:
            config = config.replace("HBM3E_REFERENCE", "HBM3_REFERENCE").replace("data_rate_mtps = 9600", "data_rate_mtps = 6400")
            if profile == "hbm16":
                config = config.replace("channel_capacity_mib = 768", "channel_capacity_mib = 512")
        if enabled is not None:
            config += f"remote_enable = {enabled}\n"
        if manifest is not None:
            config += "memory_manifest = addresses.csv\n"
        config += (f"remote_bandwidth_gbs = {bw}\nremote_rtt_ns = {rtt}\nremote_outstanding_limit = {cap}\n"
                   "memory_routing_trace = routing.csv\n" + extra)
        (directory / "ramulator.cfg").write_text(config)
        command = [str(self.build / "remote_bridge"), "ramulator.cfg", scenario, str(count), str(size), str(partitions)]
        (directory / "command.txt").write_text(" ".join(command) + "\n")
        result = subprocess.run(command, cwd=directory, text=True, capture_output=True, timeout=60)
        (directory / "smoke.log").write_text(result.stdout + result.stderr)
        if not success:
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            return result.stderr
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        stats = {}
        for line in (directory / "memory-path.stats").read_text().splitlines():
            fields = line.split()
            if fields[0].startswith("memory_path."):
                stats[fields[0].split(".", 1)[1]] = float(fields[1])
        for key in ("local", "remote"):
            self.assertEqual(stats[f"{key}_accepted_requests"], stats[f"{key}_completed_requests"])
            self.assertEqual(stats[f"{key}_accepted_bytes"], stats[f"{key}_completed_bytes"])
            self.assertEqual(stats[f"{key}_outstanding"], 0)
        self.assertEqual(stats["bridge_response_queue"], 0)
        self.assertEqual(stats["remote_service_queue"], 0)
        self.assertEqual(stats["remote_ready_queue"], 0)
        with (directory / "routing.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), count)
        self.assertEqual(len({r["request_uid"] for r in rows}), count)
        expected_writes = count // 4 if scenario == "mixed" else (count if scenario == "write" else 0)
        self.assertEqual(sum(r["operation"] == "W" for r in rows), expected_writes)
        self.assertTrue(all(r["operation"] in {"R", "W"} for r in rows))
        self.assertEqual(sum(int(r["size_bytes"]) for r in rows if r["route"] == "remote"), stats["remote_accepted_bytes"])
        stats["result"] = next(line for line in result.stdout.splitlines() if line.startswith("RESULT "))
        stats["routing"] = rows
        stats["ramulator"] = (directory / "ramulator.stats").read_text()
        return stats

    def test_disabled_preserves_local_timing_and_mapping(self):
        original = self.run_case("no_remote_settings", enabled=None, manifest=None, scenario="mixed", count=512)
        off = self.run_case("explicit_remote_off", enabled="off", scenario="mixed", count=512)
        self.assertEqual(original["result"], off["result"])
        self.assertEqual(original["ramulator"], off["ramulator"])
        self.assertEqual(off["remote_accepted_requests"], 0)
        self.assertEqual(off["local_accepted_requests"], 512)

    def test_native_replay_byte_window(self):
        directory = self.results / "byte_window"
        directory.mkdir()
        host = (SIM / "Ramulator_configs/DDR4-2400R-config.cfg").read_text()
        (directory / "host.cfg").write_text(host + "\nremote_bandwidth_gbs = 24\nremote_rtt_ns = 1000\n"
                                            "remote_outstanding_limit = 1\n")
        # A read straddles byte 85, then a write lands entirely above it.
        (directory / "requests").write_text("phase 100 2 1\n0 0 128 0 32\n1 128 64 1 0\n" * 17)
        local = (SIM / "Ramulator_configs/HBM3E-reference.cfg").read_text()
        for cutoff, local_bytes, host_reads, host_writes in [(85, 85, 1, 1), (192, 192, 0, 0)]:
            with self.subTest(cutoff=cutoff):
                (directory / "local.cfg").write_text(local + f"\nlocal_capacity_bytes = {cutoff}\n")
                subprocess.run([str(self.build / "capacity_replay"), "local.cfg", "host.cfg", "requests", "out.csv"],
                               cwd=directory, check=True, capture_output=True, timeout=30)
                with (directory / "out.csv").open() as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 17)
                for row in rows:
                    self.assertEqual(int(row["local_bytes"]), local_bytes)
                    self.assertEqual(int(row["pcie_bytes"]), 192 - local_bytes)
                    self.assertEqual(int(row["ddr_read_bursts"]), host_reads)
                    self.assertEqual(int(row["ddr_write_bursts"]), host_writes)
                    if host_reads:
                        self.assertGreater(float(row["replay_ns"]), 2000)

    def test_isolated_latency_sizes_and_clock_domains(self):
        for profile in ("hbm", "vlpddr"):
            tick = 2000 / (6400 if profile == "hbm" else 8533)
            for size in (32, 64, 128):
                with self.subTest(profile=profile, size=size):
                    s = self.run_case(f"isolated_{profile}_{size}", size=size, profile=profile)
                    target = 1000 + size / 24
                    self.assertGreaterEqual(s["time_ns"], target - 1e-9)
                    self.assertLess(s["time_ns"], target + tick + 1e-9)
                    self.assertAlmostEqual(s["remote_latency_mean_ns"], s["time_ns"])
                    self.assertAlmostEqual(s["remote_link_busy_ns"], size / 24)
                    self.assertEqual(s["local_accepted_requests"], 0)
                    for key in ("read_transaction_bytes", "write_transaction_bytes", "incoming_requests"):
                        match = re.search(rf"(?m)^\s*ramulator\.{key}\s+(\S+)", s["ramulator"])
                        self.assertIsNotNone(match, key)
                        self.assertEqual(float(match[1]), 0)

    def test_streaming_global_bandwidth_and_fractional_timing(self):
        for bw in (16, 24, 32, 48):
            results = []
            for partitions in (1, 6):
                # RTT=0 isolates serialization, including non-integral per-request ticks.
                s = self.run_case(f"stream_bw{bw}_p{partitions}", count=4096, size=64,
                                  partitions=partitions, bw=bw, rtt=0)
                expected = 4096 * 64 / bw
                self.assertGreaterEqual(s["time_ns"], expected - 1e-8)
                self.assertLess(s["time_ns"], expected + 0.3125 + 1e-8)
                self.assertLessEqual(s["remote_achieved_gbs"], bw + 1e-9)
                self.assertGreater(s["remote_achieved_gbs"], 0.99 * bw)
                results.append(s["time_ns"])
            self.assertEqual(*results)
        s = self.run_case("stream_default_link", count=8192, size=64)
        self.assertGreater(s["remote_achieved_gbs"], 22.5)
        self.assertLessEqual(s["remote_achieved_gbs"], 24)
        self.assertAlmostEqual(s["remote_link_busy_ns"], 8192 * 64 / 24, places=7)

    def test_global_cap_rtt_and_response_backpressure(self):
        for cap in (128, 512, 2048):
            s = self.run_case(f"cap_{cap}", count=4096, size=64, cap=cap)
            self.assertEqual(s["remote_high_water"], cap)
            self.assertLessEqual(s["remote_achieved_gbs"], 24)
            if cap == 128:
                self.assertLess(s["remote_achieved_gbs"], cap * 64 / 1000)
                self.assertGreater(s["remote_credit_stall_attempts"], 0)
        for rtt in (500, 2000):
            s = self.run_case(f"rtt_{rtt}", rtt=rtt, size=64)
            self.assertLess(abs(s["time_ns"] - (rtt + 64 / 24)), 0.3125 + 1e-9)
        s = self.run_case("backpressure", scenario="backpressure", count=128, cap=12, size=64)
        self.assertEqual(s["remote_high_water"], 12)
        self.assertGreater(s["remote_credit_stall_attempts"], 0)
        self.assertGreater(s["remote_response_stall_partition_ticks"], 0)
        self.assertGreater(s["remote_latency_max_ns"], 4000)

    def test_mixed_routing_and_duplicate_addresses(self):
        s = self.run_case("mixed", scenario="mixed", count=256)
        self.assertEqual(s["remote_accepted_requests"], 64)
        self.assertEqual(s["local_accepted_requests"], 192)
        for row in s["routing"]:
            self.assertEqual(row["route"], "remote" if row["kind"] == "weight" else "local")
        self.run_case("same_address_remote", scenario="duplicate_address", count=64, cap=8)
        self.run_case("same_address_local", scenario="duplicate_address", count=64, enabled="off")
        s = self.run_case("line_expansion", scenario="line_offset")
        self.assertEqual(s["routing"][0]["transfer_base"], "0x1003fff80")
        s = self.run_case("instructions", scenario="instruction")
        self.assertEqual(s["local_accepted_requests"], 1)
        s = self.run_case("split_sectors", scenario="sectors", size=32, count=4)
        self.assertEqual(s["remote_accepted_requests"], 4)
        self.assertEqual(s["remote_completed_bytes"], 128)

    def test_profiles_capacity_and_bandwidth(self):
        for profile, capacity, peak in (("hbm", 24, 819.2e9), ("hbm16", 16, 819.2e9),
                                        ("vlpddr", 76, 1297.016e9)):
            s = self.run_case(f"profile_{profile}", profile=profile, enabled="off", count=128)
            for name, value in (("dram_capacity", capacity * 2**30), ("maximum_bandwidth", peak)):
                match = re.search(rf"(?m)^\s*ramulator\.{name}\s+(\S+)", s["ramulator"])
                self.assertEqual(float(match[1]), value)

    def test_seven_weight_matrices_at_identical_addresses(self):
        base = 0x100000000
        manifest = "name,base,size_bytes,kind\n"
        names = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
        for name, mib in zip(names, (50, 10, 10, 50, 135, 135, 135)):
            size = mib * 2**20
            manifest += f"{name},{base:#x},{size},weight\n"
            base += size
        traces = []
        for mode in ("on", "off"):
            s = self.run_case(f"seven_matrices_{mode}", scenario="manifest_weights", count=7, enabled=mode, manifest=manifest)
            self.assertEqual(s["remote_accepted_requests"], 7 if mode == "on" else 0)
            self.assertEqual(sorted(r["name"] for r in s["routing"]), sorted(names))
            traces.append(sorted((r["name"], r["raw_address"], r["size_bytes"]) for r in s["routing"]))
        self.assertEqual(*traces)

    def test_invalid_manifest_and_transfer_rejection(self):
        bad = ["bad header\n", "name,base,size_bytes,kind\n", MANIFEST + "x,0x100000080,128,kv\n",
               MANIFEST.replace("weight,0x", "kv,0x", 1), MANIFEST.replace(",kv\n", ",bad\n"),
               MANIFEST.replace("4194304", "0", 1), MANIFEST.replace("0x100000000", "0x100000001"),
               MANIFEST.replace("4194304", "4194303", 1), MANIFEST.replace("0x100000000", "4294967296"),
               MANIFEST.replace("4194304", "-1", 1), MANIFEST.replace("4194304", "128junk", 1),
               MANIFEST.replace("0x100000000", "0xfffffffffffffff0"),
               MANIFEST.replace("0x100000000", "0x8000000000000000"),
               MANIFEST.replace("weight,0x", '"weight",0x', 1)]
        for i, manifest in enumerate(bad):
            with self.subTest(manifest=i):
                self.run_case(f"invalid_manifest_{i}", manifest=manifest, success=False)
        for scenario, size in (("write", 128), ("unmapped", 128), ("unaligned", 64), ("stream", 256), ("stream", 48)):
            with self.subTest(scenario=scenario, size=size):
                self.run_case(f"invalid_{scenario}_{size}", scenario=scenario, size=size, success=False)
        self.run_case("missing_manifest", manifest=None, success=False)
        error = self.run_case("cross_boundary", scenario="cross_boundary", success=False)
        self.assertIn("cross-boundary", error)

    def test_invalid_link_parameters(self):
        cases = [{"enabled": "yes"}, {"cap": 0}, {"cap": 1.5}, {"cap": -1}, {"cap": "nan"},
                 {"bw": 0}, {"bw": "inf"}, {"bw": "24oops"}, {"rtt": -1}, {"rtt": "nan"}]
        for i, kwargs in enumerate(cases):
            with self.subTest(kwargs=kwargs):
                self.run_case(f"invalid_link_{i}", success=False, **kwargs)

    def test_rtx3070_compute_profile(self):
        manifest = SIM / "tests/fixtures/remote-addresses.csv"
        legacy, ampere = (self.results / p for p in ("legacy_compute", "rtx3070_compute"))
        generate(legacy, manifest)
        rows = generate(ampere, manifest, compute_profile="rtx3070")
        for row in rows:
            old, new = (p / row["configuration"] for p in (legacy, ampere))
            self.assertEqual((old / "ramulator.cfg").read_bytes(), (new / "ramulator.cfg").read_bytes())
            gpu = (new / "gpgpusim.config").read_text()
            options = dict(re.findall(r"^(-\S+)\s+(\S+)", gpu, re.M))
            clocks = tuple(map(float, options["-gpgpu_clock_domains"].split(":")))
            self.assertEqual(clocks, (1725., 700., 700., row["dram_clock_MHz"]))
            clusters = int(options["-gpgpu_n_clusters"])
            sms = clusters * int(options["-gpgpu_n_cores_per_cluster"])
            self.assertEqual(sms * int(options["-gpgpu_num_sp_units"]) * 32, 5888)
            subpartitions = int(options["-gpgpu_n_mem"]) * int(options["-gpgpu_n_sub_partition_per_mchannel"])
            endpoints = clusters + subpartitions
            self.assertIn(f"k = {endpoints};", (new / "config_fermi_islip.icnt").read_text())

    def test_launch_config_generation(self):
        manifest = self.results / "generator-addresses.csv"
        manifest.write_text(MANIFEST)
        for capacity in (24, 16):
            output = self.results / f"generated_{capacity}"
            rows = generate(output, manifest, hbm_gib=capacity, routing_trace=True)
            common = None
            for row in rows:
                directory = output / row["configuration"]
                gpu = (directory / "gpgpusim.config").read_text()
                for key in ("-gpgpu_clock_domains", "-gpgpu_dram_buswidth"):
                    gpu = setting(gpu, key, "<memory-specific>")
                if common is None:
                    common = gpu
                self.assertEqual(gpu, common)
                self.assertEqual((directory / "addresses.csv").read_bytes(), manifest.read_bytes())
                result = subprocess.run([str(self.build / "remote_bridge"), "ramulator.cfg", "mixed", "16", "128", "6"],
                                        cwd=directory, text=True, capture_output=True, timeout=60)
                (directory / "smoke.log").write_text(result.stdout + result.stderr)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            with self.assertRaises(FileExistsError):
                generate(output, manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path)
    parser.add_argument("--results", type=Path, help="Retain configs, commands, routing traces and logs")
    args, remaining = parser.parse_known_args()
    RemoteMemoryTest.build = args.build.resolve() if args.build else None
    RemoteMemoryTest.results = args.results.resolve() if args.results else None
    unittest.main(argv=[__file__] + remaining)

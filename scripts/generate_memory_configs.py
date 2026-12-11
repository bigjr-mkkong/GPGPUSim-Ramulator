#!/usr/bin/env python3
"""Generate matched local HBM3, remote-weight HBM3 and local VLPDDR memory configs."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil

SIM = Path(__file__).resolve().parents[1]


def setting(text, key, value):
    text, count = re.subn(rf"(?m)^{re.escape(key)}\s+[^\n]*$", lambda _: f"{key} {value}", text)
    if count != 1:
        raise ValueError(f"Expected one {key} setting, found {count}")
    return text


COMPUTE_PROFILES = ("gtx480", "rtx3070")


def generate(output, manifest, hbm_gib=24, bandwidth=24.0, rtt=1000.0, cap=1024, routing_trace=False,
             compute_profile="gtx480"):
    if compute_profile not in COMPUTE_PROFILES:
        raise ValueError(f"Unknown compute profile: {compute_profile}")
    if hbm_gib not in (16, 24) or not math.isfinite(bandwidth) or bandwidth <= 0 or not math.isfinite(rtt) or rtt < 0:
        raise ValueError("Invalid memory capacity, bandwidth or RTT")
    if not isinstance(cap, int) or not 0 < cap <= 2**32 - 1:
        raise ValueError("Outstanding limit must be a positive unsigned integer")
    manifest = Path(manifest).resolve(strict=True)
    # The production C++ parser is authoritative and checks every tensor range at launch.
    manifest_bytes = manifest.read_bytes()
    if not manifest_bytes.startswith(b"name,base,size_bytes,kind"):
        raise ValueError("Expected the shared address-manifest CSV")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)  # Never overwrite another owner's run.
    base_gpu = (SIM / "configs/GTX480/gpgpusim.config").read_text()
    interconnect = (SIM / "configs/GTX480/config_fermi_islip.icnt").read_text()
    core_mhz = 700
    if compute_profile == "rtx3070":
        core_mhz = 1725
        # GA104 scalar FP32 target: 46 SMs, four 32-lane warp pipelines per SM.
        for key, value in {
            "-gpgpu_n_clusters": 46, "-gpgpu_num_sp_units": 4, "-gpgpu_num_sched_per_core": 4,
            "-gpgpu_pipeline_widths": "4,1,1,4,1,1,4", "-gpgpu_shader_registers": 65536,
            "-gpgpu_shader_cta": 16, "-gpgpu_operand_collector_num_units_sp": 12,
            "-gpgpu_operand_collector_num_in_ports_sp": 4, "-gpgpu_operand_collector_num_out_ports_sp": 4,
            # These two memory delays use core cycles. Preserve their time in ns.
            "-dram_latency": round(100 * core_mhz / 700), "-rop_latency": round(120 * core_mhz / 700),
        }.items():
            base_gpu = setting(base_gpu, key, value)
        base_gpu += "\n-gpgpu_inst_fetch_throughput 2\n"
        # One fly-network endpoint per SM cluster plus twelve L2 subpartitions.
        interconnect = setting(interconnect, "k", "= 58;")
    rows = []
    for name, remote, blade in (("hbm3_local", False, False), ("hbm3_remote", True, False),
                                ("vlpddr_local", False, True)):
        directory = output / name
        directory.mkdir()
        rate, channels, width, per_channel_mib = (8533, 76, 16, 1024) if blade else (6400, 32, 32, hbm_gib * 32)
        template = "LPDDR5X-blade.cfg" if blade else "HBM3E-reference.cfg"
        ram = (SIM / "Ramulator_configs" / template).read_text()
        for key, value in {"standard": "LPDDR5X_BLADE" if blade else "HBM3_REFERENCE", "channels": channels,
                           "data_rate_mtps": rate, "channel_capacity_mib": per_channel_mib}.items():
            ram = setting(ram, key, f"= {value}")
        if blade:
            ram = setting(ram, "channels_per_blade", "= 4")
        ram += (f"\n# Direct remote reads after cache lookup; payload-link assumptions, not measurements.\n"
                f"remote_enable = {'on' if remote else 'off'}\n"
                f"memory_manifest = addresses.csv\nremote_bandwidth_gbs = {bandwidth}\n"
                f"remote_rtt_ns = {rtt}\nremote_outstanding_limit = {cap}\n"
                "memory_path_stats = memory-path.stats\n")
        if routing_trace:
            ram += "memory_routing_trace = memory-routing.csv\n"
        (directory / "ramulator.cfg").write_text(ram)
        (directory / "addresses.csv").write_bytes(manifest_bytes)
        gpu = base_gpu
        for key, value in {
            "-gpgpu_clock_domains": f"{core_mhz:.1f}:700.0:700.0:{rate / 2}",
            "-gpgpu_n_mem_per_ctrlr": 1, "-gpgpu_dram_buswidth": width // 8,
            "-gpgpu_dram_burst_length": 16, "-dram_data_command_freq_ratio": 2,
            "-gpgpu_ramulator_config": "ramulator.cfg", "-gpgpu_ramulator_cache_line_size": 128,
            "-gpgpu_frfcfs_dram_sched_queue_size": 512,
        }.items():
            gpu = setting(gpu, key, value)
        (directory / "gpgpusim.config").write_text(
            "# Run from this directory. Fixed GPU/cache config; explicit memory queue capacity.\n" + gpu)
        (directory / "config_fermi_islip.icnt").write_text(interconnect)
        shutil.copyfile(SIM / "configs/GTX480/gpuwattch_gtx480.xml", directory / "gpuwattch_gtx480.xml")
        rows.append(dict(configuration=name, capacity_GiB=channels * per_channel_mib // 1024,
                         channels=channels, channel_width_bits=width, blades=19 if blade else 0,
                         data_rate_MTs=rate, dram_clock_MHz=rate / 2,
                         peak_GBs=channels * width * rate / 8000, remote_weights=remote))
    with (output / "profiles.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "generation.json").write_text(json.dumps(dict(
        manifest_source=str(manifest), manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        compute_profile=compute_profile, core_clock_MHz=core_mhz,
        hbm_capacity_GiB=hbm_gib, remote_bandwidth_GBs=bandwidth, remote_rtt_ns=rtt,
        remote_outstanding_limit=cap, scheduler_queue_per_partition=512,
        timing_status="Existing uncalibrated architectural timing assumptions",
        address_mapping_status="Identity mapping required; not verified against a decoder trace by this generator",
    ), indent=2) + "\n")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory; existing paths are rejected")
    parser.add_argument("--manifest", type=Path, required=True, help="Benchmark/tracer manifest in simulator address space")
    parser.add_argument("--hbm-gib", type=int, choices=(16, 24), default=24)
    parser.add_argument("--remote-bandwidth-gbs", type=float, default=24)
    parser.add_argument("--remote-rtt-ns", type=float, default=1000)
    parser.add_argument("--remote-outstanding-limit", type=int, default=1024)
    parser.add_argument("--routing-trace", action="store_true", help="Log accepted addresses for mapping verification")
    parser.add_argument("--compute-profile", choices=COMPUTE_PROFILES, default="gtx480")
    args = parser.parse_args()
    try:
        generate(args.output, args.manifest, args.hbm_gib, args.remote_bandwidth_gbs,
                 args.remote_rtt_ns, args.remote_outstanding_limit, args.routing_trace, args.compute_profile)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Wrote three memory configurations to {args.output}; verify addresses before production use.")


if __name__ == "__main__":
    main()

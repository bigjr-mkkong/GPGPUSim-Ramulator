// Tiny deterministic traffic through real mem_fetch objects and the production bridge.
#include "Ramulator.h"
#include "GPUwrapper.h"
#include "../src/gpgpu-sim/gpu-sim.h"
#include <iomanip>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>

unsigned long long gpu_sim_cycle = 0;
unsigned long long gpu_tot_sim_cycle = 0;
unsigned mem_access_t::sm_next_access_uid = 0;

int main(int argc, char** argv) {
    if (argc != 6) {
        std::cerr << "Usage: remote_bridge CONFIG SCENARIO COUNT BYTES PARTITIONS\n";
        return 2;
    }
    try {
        ramulator::Config config(argv[1]);
        const std::string scenario = argv[2];
        const unsigned count = std::stoul(argv[3]), bytes = std::stoul(argv[4]);
        const unsigned partitions = std::stoul(argv[5]);
        if (!count || !partitions || partitions > 6) throw std::invalid_argument("Invalid traffic dimensions");
        Ramulator ram(argv[1], 4, 128, std::stod(config["data_rate_mtps"]) * 0.5e6);
        memory_config gpu;
        gpu.icnt_flit_size = 32;
        option_parser_t options = option_parser_create();
        gpu.m_address_mapping.addrdec_setoption(options);
        gpu.m_address_mapping.init(6, 2);
        std::vector<std::unique_ptr<mem_fetch>> requests;
        std::vector<std::deque<mem_fetch*>> producers(partitions);
        std::set<mem_fetch*> outstanding, seen;
        ramulator::MemoryManifest weight_manifest;
        if (scenario == "manifest_weights") weight_manifest.load(config["memory_manifest"], 128);
        for (unsigned i = 0; i < count; ++i) {
            uint64_t address = 0x100000000ULL + uint64_t(i) * 128;
            bool write = scenario == "write";
            mem_access_type type = GLOBAL_ACC_R;
            if (scenario == "mixed") {
                // Distinct manifest regions; placement never uses a request probability.
                const uint64_t bases[] = {0x100000000ULL, 0x200000000ULL, 0x300000000ULL, 0x400000000ULL};
                address = bases[i % 4] + uint64_t(i / 4) * 128;
                write = i % 4 == 3;
            }
            if (scenario == "duplicate_address") address = 0x100000000ULL;
            if (scenario == "sectors") address = 0x100000000ULL + uint64_t(i) * bytes;
            if (scenario == "manifest_weights") {
                const auto& range = weight_manifest.ranges.at(i);
                assert(range.kind == "weight");
                address = range.base;
            }
            if (scenario == "unmapped") address = 0x500000000ULL;
            if (scenario == "line_offset") address = 0x1003fffffULL; // Last byte of weight allocation.
            if (scenario == "unaligned") address += 1;
            if (scenario == "instruction") { address = 0x80; type = INST_ACC_R; }
            if (write) type = L2_WRBK_ACC;
            mem_access_t access(type, address, bytes, write);
            requests.emplace_back(new mem_fetch(access, nullptr, 8, 0,
                write ? std::numeric_limits<unsigned>::max() : 0, 0, &gpu));
            auto* mf = requests.back().get();
            // Exercise the real partition mapping for six producers; one-producer tests
            // intentionally collapse the injection side to check the global link invariant.
            unsigned partition = partitions == 6 ? mf->get_sub_partition_id() / 2 : i % partitions;
            mf->set_mid(partition);
            producers[partition].push_back(mf);
        }
        const bool block = scenario == "backpressure";
        const unsigned return_size = block ? 1 : 8;
        const unsigned schedule_size = 512;
        if (scenario == "cross_boundary") {
            ramulator::MemoryManifest manifest;
            manifest.load(config["memory_manifest"], 128);
            manifest.find(0x1003fffc0ULL, 128);
            return 0; // The negative test must observe the parser's exception, not this branch.
        }
        uint64_t accepted = 0, completed = 0;
        long double first_completion = -1;
        uint64_t digest = 0;
        while (completed < count || ram.busy()) {
            for (unsigned p = 0; p < partitions; ++p) {
                auto& producer = producers[p];
                // A finite scheduler per partition; submit at most one request per tick.
                if (!producer.empty() && ram.pending[p] < int(schedule_size)) {
                    auto* mf = producer.front();
                    if (ram.FromGpusimDram_push(p, mf, return_size, schedule_size)) {
                        assert(outstanding.insert(mf).second);
                        producer.pop_front();
                        ++accepted;
                    }
                }
            }
            ram.tick();
            ++gpu_sim_cycle;
            for (unsigned p = 0; p < partitions; ++p) {
                ram.advance_time(p);
                auto& queue = ram.to_gpgpusim[p];
                if ((!block || ram.time_ns() >= 5000) && !queue.empty()) {
                    auto* mf = queue.front();
                    assert(mf->m_mid == p && outstanding.erase(mf) == 1 && seen.insert(mf).second);
                    queue.pop_front();
                    --ram.returned[p];
                    if (first_completion < 0) first_completion = ram.time_ns();
                    digest = digest * 131 + mf->get_request_uid() * 17 + ram.dram_ticks();
                    ++completed;
                }
                assert(ram.returned[p] == int(queue.size()));
                assert(queue.size() <= return_size && ram.pending[p] >= 0);
            }
            const auto& stats = ram.path_stats();
            assert(stats.remote_completed <= stats.remote_accepted);
            assert(stats.local_completed <= stats.local_accepted);
            if (block && ram.time_ns() > 4000 && ram.time_ns() < 4001) {
                assert(stats.remote_accepted <= std::stoul(config["remote_outstanding_limit"]) + partitions * return_size);
                assert(ram.busy());
            }
            if (gpu_sim_cycle > 2000000) throw std::runtime_error("Traffic did not drain");
        }
        assert(accepted == count && completed == count && outstanding.empty() && seen.size() == count);
        for (unsigned p = 0; p < partitions; ++p) assert(ram.pending[p] == 0 && ram.returned[p] == 0);
        ram.finish();
        option_parser_destroy(options);
        std::cout << std::setprecision(18) << "RESULT " << accepted << ' ' << completed << ' '
                  << ram.dram_ticks() << ' ' << ram.time_ns() << ' ' << first_completion << ' ' << digest << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

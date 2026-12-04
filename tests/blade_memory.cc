// Exercise the production GPUwrapper/Memory/Controller path without CUDA.
#include "GPUwrapper.h"
#include "Memory.h"
#include "LPDDR4.h"
#include <iomanip>
#include <iostream>
#include <set>
#include <stdexcept>

using namespace ramulator;

int main(int argc, char** argv) {
    if (argc != 6) {
        std::cerr << "Usage: blade_memory CONFIG STATS REQUESTS_PER_CHANNEL WRITE_EVERY CACHELINE\n";
        return 2;
    }
    try {
        Config config(argv[1]);
        config.set_core_num(1);
        int count = std::stoi(argv[3]);
        int write_every = std::stoi(argv[4]);
        int line = std::stoi(argv[5]);
        if (count <= 0 || write_every < 0) throw std::invalid_argument("Invalid traffic counts");
        GPUwrapper wrapper(config, line);
        auto* memory = dynamic_cast<Memory<LPDDR4>*>(wrapper.mem);
        assert(memory);
        const int channels = config.get_channels();
        const bool proposal = memory->proposal_profile;
        const int tx = 1 << memory->tx_bits;
        assert(memory->cacheline_size == line);
        if (proposal) {
            int width = config["standard"] == "LPDDR5X_BLADE" ? 16 : 32;
            assert(memory->spec->channel_width == width && tx == width * 2);
            assert(memory->spec->speed_entry.nBL == 8);
        }
        Stats_ramulator::statlist.output(argv[2]);

        // Check controller selection, high address bits and every row, including
        // the non-power-of-two HBM capacity. Separate from timed traffic below.
        if (proposal) {
            std::set<std::vector<int>> addresses;
            const int rows = memory->spec->org_entry.count[int(LPDDR4::Level::Row)];
            const long row_stride = long(channels) * 16 * 1024 * memory->spec->channel_width / 8;
            std::vector<long> probes = {0L, (rows - 1) * row_stride};
            if (rows * row_stride > (1L << 32)) probes.push_back(1L << 32);
            for (long address : probes) {
                auto decoded = memory->decode_address(address);
                assert(decoded[0] == (address / line) % channels);
                assert(decoded[int(LPDDR4::Level::Row)] == address / row_stride);
                assert(addresses.insert(decoded).second);
            }
        }

        // Each channel gets its own producer, so backpressure cannot create a
        // shared injection bottleneck. This is a DRAM test, not a GPU workload.
        std::vector<int> sent(channels, 0);
        std::set<long> completed;
        long reads = 0, writes = 0, ticks = 0;
        const long base = ((1L << 32) / (channels * line) + 1) * channels * line;
        while (true) {
            bool all_sent = true;
            for (int channel = 0; channel < channels; ++channel) {
                if (sent[channel] == count) continue;
                all_sent = false;
                bool write = write_every && sent[channel] % write_every == 0;
                long address = base + (long(sent[channel]) * channels + channel) * line;
                Request req(address, write ? Request::Type::WRITE : Request::Type::READ,
                    [&completed, line](Request& done) {
                        assert(done.addr >= (1L << 32));
                        assert(done.addr % line == 0);
                        assert(completed.insert(done.addr).second);
                    }, 0);
                if (wrapper.send(req)) {
                    const auto& queue = write ? memory->ctrls[channel]->writeq : memory->ctrls[channel]->readq;
                    assert(!queue.q.empty() && queue.q.back().addr_vec[0] == channel);
                    ++sent[channel];
                    write ? ++writes : ++reads;
                }
            }
            if (all_sent && memory->pending_requests() == 0) break;
            wrapper.tick();
            if (++ticks > long(count) * 1000 + 1000000)
                throw std::runtime_error("DRAM traffic failed to drain");
        }
        assert(long(completed.size()) == reads);
        // Writes leave the queue at their final CAS; include the data-bus tail.
        for (int i = 0; i < memory->spec->speed_entry.nCWL + memory->spec->speed_entry.nBL; ++i) {
            wrapper.tick();
            ++ticks;
        }
        const double achieved = (reads + writes) * line / (ticks * wrapper.tCK);
        const double peak = memory->spec->speed_entry.rate * memory->spec->channel_width * channels / 8000.0;
        assert(achieved > 0 && achieved <= peak);
        wrapper.finish();
        Stats_ramulator::statlist.printall();
        std::cout << std::setprecision(12) << "channels,read_requests,write_requests,cycles,peak_GBs,achieved_GBs\n"
                  << channels << ',' << reads << ',' << writes << ',' << ticks << ',' << peak << ',' << achieved << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

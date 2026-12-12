// Replay post-L2 requests through the native GPU-local and host DRAM controllers.
#include "DDR4.h"
#include "GPUwrapper.h"
#include "LPDDR4.h"
#include "Memory.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <queue>
#include <stdexcept>
#include <tuple>

using namespace ramulator;

static void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

struct Transfer {
    long address;
    int bytes;
    bool write;
    int bursts_remaining;
    long next_burst;
    double ready;
    long sequence;
};

struct Earlier {
    bool operator()(const std::shared_ptr<Transfer>& a, const std::shared_ptr<Transfer>& b) const {
        return std::tie(a->ready, a->sequence) > std::tie(b->ready, b->sequence);
    }
};

class Host {
    GPUwrapper& ddr;
    const double bandwidth, half_rtt;
    const long limit;
    double link_free = 0;
    unsigned outstanding = 0;
    long sequence = 0;
    std::priority_queue<std::shared_ptr<Transfer>, std::vector<std::shared_ptr<Transfer>>, Earlier> ingress;
    std::priority_queue<double, std::vector<double>, std::greater<double>> acks;
    double now = 0;

    double serialize_payload(double now, int bytes) {
        link_free = std::max(link_free, now) + bytes / bandwidth;
        return link_free;
    }
public:
    unsigned high_water = 0;
    long reads = 0, writes = 0, read_callbacks = 0;
    Host(GPUwrapper& ddr, const Config& cfg)
        : ddr(ddr), bandwidth(std::stod(cfg["remote_bandwidth_gbs"])),
          half_rtt(std::stod(cfg["remote_rtt_ns"]) / 2),
          limit(std::stol(cfg["remote_outstanding_limit"])) {
        check(std::isfinite(bandwidth) && bandwidth > 0 && std::isfinite(half_rtt) &&
              half_rtt >= 0 && limit > 0 && limit <= std::numeric_limits<unsigned>::max(),
              "Invalid link configuration");
    }
    bool send(long address, int bytes, bool write, double time) {
        if (outstanding == limit) return false;
        long first = address & ~63L;
        double ready = (write ? serialize_payload(time, bytes) : time) + half_rtt;
        ingress.push(std::make_shared<Transfer>(Transfer{address, bytes, write,
                    int((address + bytes - first + 63) / 64), first, ready, sequence++}));
        high_water = std::max(high_water, ++outstanding);
        return true;
    }
    void advance(double time) {
        now = time;
        while (!acks.empty() && acks.top() <= now) {
            acks.pop();
            --outstanding;
        }
        while (!ingress.empty() && ingress.top()->ready <= now) {
            auto transfer = ingress.top();
            Request req(transfer->next_burst, transfer->write ? Request::Type::WRITE : Request::Type::READ,
                [this,transfer](Request&) {
                    ++read_callbacks;
                    if (--transfer->bursts_remaining == 0) acks.push(serialize_payload(now, transfer->bytes) + half_rtt);
                }, 0);
            if (!ddr.send(req)) break;
            if (transfer->write) ++writes;
            else ++reads;
            transfer->next_burst += 64;
            if (transfer->next_burst >= transfer->address + transfer->bytes) {
                // Posted writes acknowledge host admission. Kernel barriers drain the DDR queues.
                if (transfer->write) acks.push(now + half_rtt);
                ingress.pop();
            }
        }
    }
    bool empty() const { return outstanding == 0; }
};

// Input carries the original within-kernel arrival time in ns, packed byte address,
// transfer size, write flag and original byte offset. Kernel headers give intervals and counts.
int main(int argc, char **argv) {
    try {
        check(argc == 5, "Usage: capacity_replay LOCAL.cfg HOST.cfg TRACE OUTPUT.csv");
        Config local_config(argv[1]), host_config(argv[2]);
        local_config.set_core_num(1);
        host_config.set_core_num(1);
        GPUwrapper local(local_config, 128), ddr(host_config, 64);
        auto *local_memory = dynamic_cast<Memory<LPDDR4>*>(local.mem);
        auto *host_memory = dynamic_cast<Memory<DDR4>*>(ddr.mem);
        check(local_memory && host_memory && host_memory->spec->channel_width == 64, "Unexpected DRAM model");
        const long capacity = std::stol(local_config["local_capacity_bytes"]);
        check(capacity > 0 && capacity <= (long(local_config.get_channels()) *
              local_config.get_int_value("channel_capacity_mib") << 20), "Invalid local window");
        Host host(ddr, host_config);
        std::ifstream trace(argv[3]);
        std::ofstream out(argv[4]);
        check(trace.good() && out.good(), "Cannot open trace or output");
        out << std::setprecision(15)
            << "kernel,reference_ns,replay_ns,requests,source_writes,local_bytes,pcie_bytes,"
               "local_read_requests,local_write_requests,ddr_read_bursts,ddr_write_bursts,"
               "local_dram_read_bytes,local_dram_write_bytes,ddr_dram_read_bytes,ddr_dram_write_bytes\n";
        long local_ticks = 0, host_ticks = 0, local_callbacks = 0, kernel_count = 0;
        auto time_ns = [&]() { return local_ticks * local.tCK; };
        auto step = [&]() {
            double next = (local_ticks + 1) * local.tCK;
            while ((host_ticks + 1) * ddr.tCK <= next) {
                host.advance(++host_ticks * ddr.tCK);
                ddr.tick();
            }
            ++local_ticks;
            local.tick();
        };
        auto local_controller = local_memory->ctrls.front();
        auto host_controller = host_memory->ctrls.front();
        std::string kernel;
        while (trace >> kernel) {
            double reference_ns;
            long count, expected_writes;
            check(bool(trace >> reference_ns >> count >> expected_writes) && reference_ns > 0 && count > 0,
                  "Invalid kernel header");
            double start = time_ns(), previous_issue = -1;
            long local_bytes = 0, pcie_bytes = 0, local_reads = 0, local_writes = 0, writes = 0;
            const long callbacks_at_start = local_callbacks;
            const long host_reads_at_start = host.reads, host_writes_at_start = host.writes;
            const auto local_read_bytes_at_start = local_controller->read_transaction_bytes->value();
            const auto local_write_bytes_at_start = local_controller->write_transaction_bytes->value();
            const auto host_read_bytes_at_start = host_controller->read_transaction_bytes->value();
            const auto host_write_bytes_at_start = host_controller->write_transaction_bytes->value();
            for (long i = 0; i < count; ++i) {
                double issue;
                long address;
                int bytes, write_flag, offset;
                check(bool(trace >> issue >> address >> bytes >> write_flag >> offset) && issue >= previous_issue && issue >= 0 &&
                      issue <= reference_ns + 32 && address >= 0 && address < (1L << 32) &&
                      bytes > 0 && bytes <= 128 && offset >= 0 && offset < bytes &&
                      (write_flag == 0 || write_flag == 1), "Bad trace request");
                previous_issue = issue;
                while (time_ns() < start + issue) step();
                int resident = std::max(0L, std::min(long(bytes), capacity - address));
                if (resident) {
                    // The GPU bridge preserves the raw byte offset for write-queue forwarding.
                    const long local_address = address + (offset < resident ? offset : 0);
                    Request req(local_address, write_flag ? Request::Type::WRITE : Request::Type::READ,
                                [&](Request&) { ++local_callbacks; }, 0);
                    while (!local.send(req)) step();
                    local_bytes += resident;
                    local_writes += write_flag;
                    local_reads += 1 - write_flag;
                }
                if (resident < bytes) {
                    while (!host.send(address + resident, bytes - resident, write_flag, time_ns())) step();
                    pcie_bytes += bytes - resident;
                }
                writes += write_flag;
            }
            while (!host.empty() || local.mem->pending_requests() || ddr.mem->pending_requests()) step();
            // Legacy Ramulator retires a write at its final CAS. Allow its data-bus tail.
            const auto& local_speed = local_memory->spec->speed_entry;
            const auto& host_speed = host_memory->spec->speed_entry;
            const double tail = std::max(local_writes ? local.tCK * (local_speed.nCWL + local_speed.nBL) : 0.,
                host.writes > host_writes_at_start ? ddr.tCK * (host_speed.nCWL + host_speed.nBL) : 0.);
            double end = std::max(start + reference_ns, time_ns() + tail);
            while (time_ns() < end) step();
            check(writes == expected_writes && local_callbacks - callbacks_at_start == local_reads &&
                  host.read_callbacks == host.reads, "DRAM completion or operation count mismatch");
            out << kernel << ',' << reference_ns << ',' << time_ns() - start << ',' << count << ',' << writes
                << ',' << local_bytes << ',' << pcie_bytes << ',' << local_reads << ',' << local_writes
                << ',' << host.reads - host_reads_at_start << ',' << host.writes - host_writes_at_start
                << ',' << local_controller->read_transaction_bytes->value() - local_read_bytes_at_start
                << ',' << local_controller->write_transaction_bytes->value() - local_write_bytes_at_start
                << ',' << host_controller->read_transaction_bytes->value() - host_read_bytes_at_start
                << ',' << host_controller->write_transaction_bytes->value() - host_write_bytes_at_start
                << std::endl;
            ++kernel_count;
        }
        check(trace.eof() && kernel_count == 17 && out.good(), "Incomplete decoder replay");
        local.finish();
        ddr.finish();
        std::cout << "local_ticks=" << local_ticks << " host_ticks=" << host_ticks
                  << " peak_host_outstanding=" << host.high_water << " elapsed_ns="
                  << std::setprecision(15) << time_ns() << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

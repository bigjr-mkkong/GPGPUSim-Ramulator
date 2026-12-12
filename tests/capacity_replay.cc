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
#include <memory>
#include <queue>
#include <stdexcept>

using namespace ramulator;

static void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

struct Transfer {
    long address;
    int bytes;
    bool write;
    int left;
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
    double payload(double now, int bytes) {
        link_free = std::max(link_free, now) + bytes / bandwidth;
        return link_free;
    }
public:
    double now = 0;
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
        double ready = (write ? payload(time, bytes) : time) + half_rtt;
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
            auto t = ingress.top();
            Request req(t->next_burst, t->write ? Request::Type::WRITE : Request::Type::READ,
                [this,t](Request&) {
                    ++read_callbacks;
                    if (--t->left == 0) acks.push(payload(now, t->bytes) + half_rtt);
                }, 0);
            if (!ddr.send(req)) break;
            if (t->write) ++writes;
            else ++reads;
            t->next_burst += 64;
            if (t->next_burst >= t->address + t->bytes) {
                // Posted writes acknowledge host admission. Kernel barriers drain the DDR queues.
                if (t->write) acks.push(now + half_rtt);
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
        Config lcfg(argv[1]), hcfg(argv[2]);
        lcfg.set_core_num(1);
        hcfg.set_core_num(1);
        GPUwrapper local(lcfg, 128), ddr(hcfg, 64);
        auto *lm = dynamic_cast<Memory<LPDDR4>*>(local.mem);
        auto *dm = dynamic_cast<Memory<DDR4>*>(ddr.mem);
        check(lm && dm && dm->spec->channel_width == 64, "Unexpected DRAM model");
        const long capacity = std::stol(lcfg["local_capacity_bytes"]);
        check(capacity > 0 && capacity <= (long(lcfg.get_channels()) *
              lcfg.get_int_value("channel_capacity_mib") << 20), "Invalid local window");
        Host host(ddr, hcfg);
        std::ifstream trace(argv[3]);
        std::ofstream out(argv[4]);
        check(trace.good() && out.good(), "Cannot open trace or output");
        out << std::setprecision(15)
            << "kernel,reference_ns,replay_ns,requests,source_writes,local_bytes,pcie_bytes,"
               "local_read_requests,local_write_requests,ddr_read_bursts,ddr_write_bursts,"
               "local_dram_read_bytes,local_dram_write_bytes,ddr_dram_read_bytes,ddr_dram_write_bytes\n";
        long lticks = 0, hticks = 0, local_callbacks = 0, kernel_count = 0;
        auto time = [&]() { return lticks * local.tCK; };
        auto step = [&]() {
            double next = (lticks + 1) * local.tCK;
            while ((hticks + 1) * ddr.tCK <= next) {
                host.advance(++hticks * ddr.tCK);
                ddr.tick();
            }
            ++lticks;
            local.tick();
        };
        auto lc = lm->ctrls.front();
        auto hc = dm->ctrls.front();
        std::string kernel;
        while (trace >> kernel) {
            double baseline;
            long count, expected_writes;
            check(bool(trace >> baseline >> count >> expected_writes) && baseline > 0 && count > 0,
                  "Invalid kernel header");
            double start = time(), prev = -1;
            long lb = 0, rb = 0, lr = 0, lw = 0, writes = 0, returned = local_callbacks;
            long hr = host.reads, hw = host.writes;
            auto lread = lc->read_transaction_bytes->value(), lwrite = lc->write_transaction_bytes->value();
            auto hread = hc->read_transaction_bytes->value(), hwrite = hc->write_transaction_bytes->value();
            for (long i = 0; i < count; ++i) {
                double issue;
                long address;
                int bytes, w, offset;
                check(bool(trace >> issue >> address >> bytes >> w >> offset) && issue >= prev && issue >= 0 &&
                      issue <= baseline + 32 && address >= 0 && address < (1L << 32) &&
                      bytes > 0 && bytes <= 128 && offset >= 0 && offset < bytes &&
                      (w == 0 || w == 1), "Bad trace request");
                prev = issue;
                while (time() < start + issue) step();
                int resident = std::max(0L, std::min(long(bytes), capacity - address));
                if (resident) {
                    // The GPU bridge preserves the raw byte offset for write-queue forwarding.
                    Request req(address + (offset < resident ? offset : 0), w ? Request::Type::WRITE : Request::Type::READ,
                                [&](Request&) { ++local_callbacks; }, 0);
                    while (!local.send(req)) step();
                    lb += resident;
                    w ? ++lw : ++lr;
                }
                if (resident < bytes) {
                    while (!host.send(address + resident, bytes - resident, w, time())) step();
                    rb += bytes - resident;
                }
                writes += w;
            }
            while (!host.empty() || local.mem->pending_requests() || ddr.mem->pending_requests()) step();
            // Legacy Ramulator retires a write at its final CAS. Allow its data-bus tail.
            const double tail = std::max(lw ? local.tCK * (lm->spec->speed_entry.nCWL + lm->spec->speed_entry.nBL) : 0.,
                host.writes > hw ? ddr.tCK * (dm->spec->speed_entry.nCWL + dm->spec->speed_entry.nBL) : 0.);
            double end = std::max(start + baseline, time() + tail);
            while (time() < end) step();
            check(writes == expected_writes && local_callbacks - returned == lr &&
                  host.read_callbacks == host.reads, "DRAM completion or operation count mismatch");
            out << kernel << ',' << baseline << ',' << time()-start << ',' << count << ',' << writes
                << ',' << lb << ',' << rb << ',' << lr << ',' << lw << ',' << host.reads-hr << ',' << host.writes-hw
                << ',' << lc->read_transaction_bytes->value()-lread << ',' << lc->write_transaction_bytes->value()-lwrite
                << ',' << hc->read_transaction_bytes->value()-hread << ',' << hc->write_transaction_bytes->value()-hwrite
                << std::endl;
            ++kernel_count;
        }
        check(trace.eof() && kernel_count == 17 && out.good(), "Incomplete decoder replay");
        local.finish();
        ddr.finish();
        std::cout << "local_ticks=" << lticks << " host_ticks=" << hticks
                  << " peak_host_outstanding=" << host.high_water << " elapsed_ns="
                  << std::setprecision(15) << time() << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

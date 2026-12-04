// Real mem_fetch objects through the GPU-to-Ramulator bridge, without CUDA.
#include "Ramulator.h"
#include "../src/gpgpu-sim/gpu-sim.h"
#include <limits>
#include <set>

unsigned long long gpu_sim_cycle = 0;
unsigned long long gpu_tot_sim_cycle = 0;
unsigned mem_access_t::sm_next_access_uid = 0;

int main(int argc, char** argv) {
    assert(argc == 2);
    Ramulator ram(argv[1], 4, 128, 4266.5e6);
    memory_config gpu;
    gpu.icnt_flit_size = 32;
    option_parser_t options = option_parser_create();
    gpu.m_address_mapping.addrdec_setoption(options);
    gpu.m_address_mapping.init(6, 2);
    std::set<mem_fetch*> outstanding;
    const int requests = 128;
    for (int i = 0; i < requests; ++i) {
        bool write = i % 4 == 0;
        // Pairs differing only above bit 31 expose truncated callback keys.
        new_addr_type address = 0x1000 + (i / 2) * 128 + ((i % 2) ? (1ULL << 32) : 0);
        mem_access_t access(write ? L2_WRBK_ACC : GLOBAL_ACC_R, address, 128, write);
        auto* mf = new mem_fetch(access, nullptr, 8, 0,
            write ? std::numeric_limits<unsigned>::max() : 0, 0, &gpu);
        mf->set_mid(mf->get_sub_partition_id() / 2);
        outstanding.insert(mf);
        assert(ram.FromGpusimDram_push(mf->m_mid, mf, 4, 16));
    }
    unsigned completed = 0;
    while (!outstanding.empty() || ram.busy()) {
        ram.tick();
        for (unsigned partition = 0; partition < 6; ++partition) {
            ram.advance_time(partition);
            auto& queue = ram.to_gpgpusim[partition];
            // Deliberately slow the return consumer to exercise backpressure.
            if (gpu_sim_cycle % 7 == 0 && !queue.empty()) {
                auto* mf = queue.front();
                assert(mf->m_mid == partition && outstanding.erase(mf) == 1);
                queue.pop_front();
                --ram.returned[partition];
                delete mf;
                ++completed;
            }
            assert(ram.returned[partition] == int(queue.size()));
            assert(ram.returned[partition] <= 4 && ram.pending[partition] >= 0);
        }
        assert(++gpu_sim_cycle < 100000);
    }
    assert(completed == requests);
    for (unsigned partition = 0; partition < 6; ++partition)
        assert(ram.pending[partition] == 0 && ram.returned[partition] == 0);
    ram.finish();
    option_parser_destroy(options);
}

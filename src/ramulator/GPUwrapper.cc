#include <map>
#include <stdexcept>

#include "GPUwrapper.h"
#include "Config.h"
#include "Request.h"
#include "MemoryFactory.h"
#include "Memory.h"
#include "DDR3.h"
#include "DDR4.h"
#include "LPDDR3.h"
#include "LPDDR4.h"
#include "GDDR5.h"
#include "WideIO.h"
#include "WideIO2.h"
#include "HBM.h"
#include "SALP.h"

using namespace ramulator;

static MemoryBase* create_proposal_memory(const Config& configs, int cacheline)
{
    const int channels = stoi(configs["channels"]);
    const bool blade = configs["standard"] == "LPDDR5X_BLADE";
    const int per_blade = configs.contains("channels_per_blade") ? stoi(configs["channels_per_blade"]) : 2;
    if (blade && per_blade != 2 && per_blade != 4)
        throw invalid_argument("LPDDR blades require two x16 channels for x32 or four for x64");
    if (channels <= 0 || (blade && channels % per_blade) || configs.get_ranks() != 1 ||
        cacheline < (blade ? 32 : 64) || cacheline > (blade ? 2048 : 4096) ||
        (cacheline & (cacheline - 1)))
        throw invalid_argument("Require complete blade channel groups, one rank and a power-of-two cache line between one burst and one bank row");
    return MemoryFactory<LPDDR4>::populate_memory(
        configs, new LPDDR4(configs), channels, 1);
}

static map<string, function<MemoryBase *(const Config&, int)> > name_to_func = {
    {"LPDDR5X_BLADE", &create_proposal_memory},
    {"HBM3E_REFERENCE", &create_proposal_memory},
    {"HBM3_REFERENCE", &create_proposal_memory},
    {"DDR3", &MemoryFactory<DDR3>::create}, {"DDR4", &MemoryFactory<DDR4>::create},
    {"LPDDR3", &MemoryFactory<LPDDR3>::create}, {"LPDDR4", &MemoryFactory<LPDDR4>::create},
    {"GDDR5", &MemoryFactory<GDDR5>::create}, 
    {"WideIO", &MemoryFactory<WideIO>::create}, {"WideIO2", &MemoryFactory<WideIO2>::create},
    {"HBM", &MemoryFactory<HBM>::create},
    {"SALP-1", &MemoryFactory<SALP>::create}, {"SALP-2", &MemoryFactory<SALP>::create}, {"SALP-MASA", &MemoryFactory<SALP>::create},
};


GPUwrapper::GPUwrapper(const Config& configs, int cacheline)
{
    const string& std_name = configs["standard"];
    assert(name_to_func.find(std_name) != name_to_func.end() && "unrecognized standard name");
    Config memory_configs = configs;
    memory_configs.set_cacheline_size(cacheline);
    mem = name_to_func[std_name](memory_configs, cacheline);
    tCK = mem->clk_ns();
}


GPUwrapper::~GPUwrapper() {
    delete mem;
}

void GPUwrapper::tick()
{
    mem->tick();
}

bool GPUwrapper::send(Request req)
{
    return mem->send(req);
}

void GPUwrapper::finish(void) {
    mem->finish();
}

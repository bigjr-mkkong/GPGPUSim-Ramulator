#ifndef MEMORY_MANIFEST_H
#define MEMORY_MANIFEST_H

#include <cstdint>
#include <string>
#include <vector>

namespace ramulator {

// Addresses are simulator-visible byte addresses; there is no implicit remapping.
class MemoryManifest {
public:
    struct Range {
        std::string name, kind;
        uint64_t base, size;
        uint64_t local_requests = 0, local_bytes = 0;
        uint64_t remote_requests = 0, remote_bytes = 0;
    };
    void load(const std::string& path, unsigned cache_line);
    size_t find(uint64_t address, uint64_t bytes) const;
    std::vector<Range> ranges;
};

}
#endif

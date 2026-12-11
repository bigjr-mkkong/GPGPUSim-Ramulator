#include "MemoryManifest.h"
#include <algorithm>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

namespace ramulator {
namespace {
uint64_t number(const std::string& text, bool hex) {
    const size_t start = hex ? 2 : 0;
    if (text.size() <= start || (hex && text.substr(0, 2) != "0x") ||
        text.find_first_not_of(hex ? "0123456789abcdefABCDEF" : "0123456789", start) != std::string::npos)
        throw std::invalid_argument("Expected 0x-prefixed hex base and unsigned decimal size");
    return std::stoull(text, nullptr, hex ? 16 : 10);
}
}

void MemoryManifest::load(const std::string& path, unsigned cache_line) {
    std::ifstream file(path);
    if (!file) throw std::invalid_argument("Cannot open memory manifest: " + path);
    std::string line;
    std::getline(file, line);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line != "name,base,size_bytes,kind")
        throw std::invalid_argument("Memory manifest header must be name,base,size_bytes,kind");
    std::set<std::string> names;
    ranges.clear();
    unsigned row = 1;
    while (std::getline(file, line)) {
        ++row;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        try {
            if (std::count(line.begin(), line.end(), ',') != 3)
                throw std::invalid_argument("Expected exactly four unquoted CSV fields");
            std::istringstream fields(line);
            Range r;
            std::string base, size;
            std::getline(fields, r.name, ',');
            std::getline(fields, base, ',');
            std::getline(fields, size, ',');
            std::getline(fields, r.kind);
            if (r.name.empty() || r.name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-/") != std::string::npos ||
                !names.insert(r.name).second)
                throw std::invalid_argument("Invalid or duplicate tensor name");
            if (r.kind != "weight" && r.kind != "kv" && r.kind != "activation" && r.kind != "workspace")
                throw std::invalid_argument("Invalid tensor kind");
            r.base = number(base, true);
            r.size = number(size, false);
            if (!r.size || r.size > std::numeric_limits<uint64_t>::max() - r.base)
                throw std::invalid_argument("Empty or overflowing address range");
            if (r.base + r.size - 1 > uint64_t(std::numeric_limits<long>::max()))
                throw std::invalid_argument("Manifest addresses must fit the legacy signed-long DRAM address type");
            if (!cache_line || r.base % cache_line || r.size % cache_line)
                throw std::invalid_argument("Manifest allocations must be cache-line aligned and padded");
            ranges.push_back(r);
        } catch (const std::exception& e) {
            throw std::invalid_argument(path + ":" + std::to_string(row) + ": " + e.what());
        }
    }
    if (file.bad() || ranges.empty()) throw std::invalid_argument("Empty or unreadable memory manifest: " + path);
    std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) { return a.base < b.base; });
    for (size_t i = 1; i < ranges.size(); ++i)
        if (ranges[i - 1].base + ranges[i - 1].size > ranges[i].base)
            throw std::invalid_argument("Overlapping memory manifest ranges: " + ranges[i - 1].name + " and " + ranges[i].name);
}

size_t MemoryManifest::find(uint64_t address, uint64_t bytes) const {
    auto next = std::upper_bound(ranges.begin(), ranges.end(), address,
        [](uint64_t addr, const Range& r) { return addr < r.base; });
    if (next != ranges.begin()) {
        const auto& r = *--next;
        if (bytes && address - r.base < r.size && bytes <= r.size - (address - r.base))
            return size_t(next - ranges.begin());
    }
    std::ostringstream error;
    error << "Unmapped or cross-boundary memory transfer: base=0x" << std::hex << address
          << std::dec << " size_bytes=" << bytes << "; verify benchmark/tracer manifest addresses";
    throw std::invalid_argument(error.str());
}
}

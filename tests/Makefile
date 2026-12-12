CXX ?= g++
CXXFLAGS ?= -O2 -g -std=c++11
BUILD ?= /tmp/gpgpusim-blade-tests
RAM = ../src/ramulator
SOURCES = Config GPUwrapper MemoryFactory MemoryManifest Controller StatType LPDDR4 LPDDR3 DDR3 DDR4 GDDR5 WideIO WideIO2 HBM SALP ALDRAM TLDRAM
OBJECTS = $(addprefix $(BUILD)/,$(addsuffix .o,$(SOURCES)))

.PHONY: all capacity_replay
all: $(BUILD)/blade_memory $(BUILD)/blade_bridge $(BUILD)/remote_bridge $(BUILD)/capacity_replay

$(BUILD):
	mkdir -p $@

$(BUILD)/%.o: $(RAM)/%.cc $(wildcard $(RAM)/*.h) | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(RAM) -c $< -o $@

$(BUILD)/blade_memory: blade_memory.cc $(OBJECTS)
	$(CXX) $(CXXFLAGS) -I$(RAM) $< $(OBJECTS) -o $@

BRIDGE_SOURCES = blade_bridge.cc $(RAM)/Ramulator.cc ../src/gpgpu-sim/mem_fetch.cc ../src/gpgpu-sim/addrdec.cc ../src/gpgpu-sim/gpu-cache.cc ../src/option_parser.cc
$(BUILD)/blade_bridge: $(BRIDGE_SOURCES) $(RAM)/Ramulator.h $(OBJECTS)
	$(CXX) $(CXXFLAGS) -ffunction-sections -fdata-sections -I$(RAM) $(BRIDGE_SOURCES) $(OBJECTS) -Wl,--gc-sections -o $@

$(BUILD)/remote_bridge: remote_bridge.cc $(filter-out blade_bridge.cc,$(BRIDGE_SOURCES)) $(RAM)/Ramulator.h $(OBJECTS)
	$(CXX) $(CXXFLAGS) -ffunction-sections -fdata-sections -I$(RAM) remote_bridge.cc $(filter-out blade_bridge.cc,$(BRIDGE_SOURCES)) $(OBJECTS) -Wl,--gc-sections -o $@

capacity_replay: $(BUILD)/capacity_replay

$(BUILD)/capacity_replay: capacity_replay.cc $(OBJECTS)
	$(CXX) $(CXXFLAGS) -I$(RAM) $< $(OBJECTS) -o $@

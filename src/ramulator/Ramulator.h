#ifndef RAMULATOR_H_
#define RAMULATOR_H_

#include <stdio.h>
#include <assert.h>
#include <vector>
#include <list>
#include <map>
#include <queue>
#include <set>
#include <functional>
#include <stdlib.h>
#include "Config.h"
#include <iostream>
#include "../gpgpu-sim/mem_fetch.h"
#include "StatType.h"
#include "MemoryManifest.h"
#include <fstream>
#include <cstdint>
extern unsigned long long  gpu_sim_cycle;
extern unsigned long long  gpu_tot_sim_cycle;

namespace ramulator{
class GPUwrapper;
class Request;
}




// This is the true interface code between ramulator and gpgpusim. 
class Ramulator {
	public:
		Ramulator(std::string config_file ,unsigned num_cpus, unsigned cache_line_size, double dram_frequency_hz);
		~Ramulator();
		ramulator::GPUwrapper *wrapper;
		void advance_time(unsigned m_id);
		bool FromGpusimDram_push(unsigned partition_id, mem_fetch* mf , int return_queue_size , int sched_queue_size);
		std::map<unsigned, std::deque<mem_fetch*> > to_gpgpusim;
		std::map<int,int> pending;
		std::map<int,int> returned;// Number of access for this m_id, back from Ramulator and waiting in the return_q. Should never ecceed the return_q capacity
		void finish();
		void tick();
		bool busy() const;
		bool from_ramulator_empty(int mid);
		bool to_gpgpusim_empty(int mid);
		bool from_gpgpusim_empty(int mid);
		struct PathStats {
			uint64_t local_accepted = 0, local_completed = 0;
			uint64_t local_accepted_bytes = 0, local_completed_bytes = 0;
			uint64_t remote_accepted = 0, remote_completed = 0;
			uint64_t remote_accepted_bytes = 0, remote_completed_bytes = 0;
			uint64_t remote_credit_stalls = 0, remote_response_stalls = 0;
			uint64_t local_backend_stalls = 0, remote_high_water = 0, local_high_water = 0;
			long double remote_latency_ns = 0, remote_max_latency_ns = 0;
			long double link_busy_ns = 0;
		};
		const PathStats& path_stats() const { return path_stats_; }
		long double time_ns() const;
		uint64_t dram_ticks() const { return dram_ticks_; }
	private:
		struct TrackedRequest {
			bool remote;
			unsigned bytes;
			long double arrival_ns;
		};
		struct RemoteTransfer { mem_fetch* mf; long double ready_ns; };
		std::map<mem_fetch*, TrackedRequest> tracked;
		std::deque<RemoteTransfer> remote_queue;
		ramulator::MemoryManifest manifest;
		bool remote_enabled = false;
		unsigned cache_line_bytes;
		uint64_t remote_limit = 1024, remote_outstanding = 0, dram_ticks_ = 0;
		long double remote_bw = 24, remote_rtt_ns = 1000, link_free_ns = 0;
		PathStats path_stats_;
		std::ofstream routing_trace;
		std::string path_stats_file;
		void complete_path(mem_fetch* mf);
		void print_path_stats() const;
		std::map<new_addr_type, std::deque<mem_fetch*> > reads;// preserve addresses above 4 GiB
		std::map<new_addr_type, std::deque<mem_fetch*> > writes;
		std::map<unsigned, std::deque<mem_fetch*> > from_ramulator; // access back from Ramulator for each m_id
		std::map<unsigned, std::deque<mem_fetch*> > from_gpgpusim;// recieved from GPGPUSim for each m_id
		std::string config_file;
		ramulator::Config configs;
		std::function<void(ramulator::Request&)> read_cb_func;
		std::function<void(ramulator::Request&)> write_cb_func;
		bool resp_stall;
		bool req_stall;
		void readComplete(ramulator::Request& req);
		void writeComplete(ramulator::Request& req);
		unsigned m_num_cores;
		int return_size;
		int sched_size;
};

#endif

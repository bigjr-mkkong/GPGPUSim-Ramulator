#include "Ramulator.h"
//#include "mem_fetch.h"
#include "../option_parser.h"
#include <functional>
#include "GPUwrapper.h"
#include "Request.h"
#include "Memory.h"
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <iomanip>
#include <memory>
#include <limits>
using namespace std;

namespace {
long double remote_number(const ramulator::Config& c, const string& key, long double fallback, bool zero_ok) {
	if (!c.contains(key)) return fallback;
	size_t end = 0;
	long double value = stold(c[key], &end);
	if (end != c[key].size() || !isfinite(value) || value < 0 || (!zero_ok && value == 0))
		throw invalid_argument("Invalid remote-memory setting: " + key);
	return value;
}
}

Ramulator::Ramulator(std::string config_file ,unsigned num_cpus, unsigned cache_line_size, double dram_frequency_hz):
	wrapper(NULL),
	config_file(config_file),
	configs(config_file),
	read_cb_func(std::bind(&Ramulator::readComplete, this, std::placeholders::_1)),
	write_cb_func(std::bind(&Ramulator::writeComplete, this, std::placeholders::_1)),
	resp_stall(false),
	req_stall(false),
	return_size(0),
	sched_size(0)

{
	cache_line_bytes = cache_line_size;
	if (configs.contains("remote_enable") && configs["remote_enable"] != "on" && configs["remote_enable"] != "off")
		throw invalid_argument("remote_enable must be on or off");
	remote_enabled = configs["remote_enable"] == "on";
	if (configs.contains("memory_manifest")) manifest.load(configs["memory_manifest"], cache_line_size);
	if (remote_enabled && manifest.ranges.empty())
		throw invalid_argument("remote_enable=on requires memory_manifest");
	remote_bw = remote_number(configs, "remote_bandwidth_gbs", 24, false);
	remote_rtt_ns = remote_number(configs, "remote_rtt_ns", 1000, true);
	long double cap = remote_number(configs, "remote_outstanding_limit", 1024, false);
	if (floor(cap) != cap || cap > numeric_limits<unsigned>::max())
		throw invalid_argument("remote_outstanding_limit must be a positive unsigned integer");
	remote_limit = static_cast<uint64_t>(cap);
	path_stats_file = configs.contains("memory_path_stats") ? configs["memory_path_stats"] : "memory-path.stats";
	if (configs.contains("memory_routing_trace")) {
		routing_trace.open(configs["memory_routing_trace"]);
		if (!routing_trace) throw invalid_argument("Cannot open memory_routing_trace output");
		routing_trace << "request_uid,partition,raw_address,transfer_base,size_bytes,name,kind,route,accepted_ns,operation\n";
	}
	configs.set_core_num(num_cpus);
	m_num_cores=num_cpus;
	unique_ptr<ramulator::GPUwrapper> candidate(new ramulator::GPUwrapper(configs, cache_line_size));
	if (!std::isfinite(dram_frequency_hz) ||
	    std::fabs(candidate->tCK * dram_frequency_hz * 1e-9 - 1.0) > 1e-4)
		throw std::invalid_argument("GPGPU-Sim DRAM clock must match Ramulator tCK (proposal rate / 2 MHz)");
	wrapper = candidate.release();
	Stats_ramulator::statlist.output("ramulator.stats");
}

Ramulator::~Ramulator(){
	delete wrapper;

}
bool Ramulator::FromGpusimDram_push(unsigned partition_id, mem_fetch* mf, int return_queue_size, int sched_queue_size) {
	return_size=return_queue_size;
	sched_size=sched_queue_size;
	assert(mf->get_type() == READ_REQUEST || mf->get_type() == WRITE_REQUEST);
	if (mf->m_mid != partition_id) throw invalid_argument("Memory request partition does not match its return destination");
	if (tracked.count(mf)) throw logic_error("Memory request accepted twice");
	bool remote = false;
	size_t range = manifest.ranges.size();
	uint64_t address = mf->get_addr();
	const unsigned bytes = mf->get_data_size();
	if (!manifest.ranges.empty()) {
		if (!bytes || bytes > cache_line_bytes || (bytes & (bytes - 1)))
			throw invalid_argument("Manifest routing requires a power-of-two transfer no larger than one cache line");
		// L2 expands a miss to a full line but retains the original byte address.
		if (bytes == cache_line_bytes) address &= ~(uint64_t(cache_line_bytes) - 1);
		else if (address % bytes) throw invalid_argument("Unaligned sector/bypass transfer");
		// Instruction fetches have a separate code address space, outside the tensor manifest.
		if (mf->get_access_type() != INST_ACC_R) {
			range = manifest.find(address, bytes);
			remote = remote_enabled && manifest.ranges[range].kind == "weight";
		}
	}
	if (remote && (mf->get_type() != READ_REQUEST || mf->isatomic()))
		throw invalid_argument("Remote weight memory supports read-only, non-atomic requests");
	if (remote && (return_queue_size <= 0 || sched_queue_size <= 0))
		throw invalid_argument("Remote memory requires finite positive bridge queues");
	if (remote && remote_outstanding == remote_limit) {
		++path_stats_.remote_credit_stalls;
		return false;
	}
	const long double service_end = remote ? max(time_ns(), link_free_ns) + bytes / remote_bw : 0;
	if (remote && (!isfinite(service_end) || !isfinite(service_end + remote_rtt_ns)))
		throw invalid_argument("Remote-memory timing overflow");
	tracked.emplace(mf, TrackedRequest{remote, bytes, time_ns()});
	if (range < manifest.ranges.size()) {
		auto& r = manifest.ranges[range];
		(remote ? r.remote_requests : r.local_requests)++;
		(remote ? r.remote_bytes : r.local_bytes) += bytes;
	}
	if (routing_trace.is_open()) {
		routing_trace << mf->get_request_uid() << ',' << partition_id << ",0x" << hex << mf->get_addr()
		              << ",0x" << address << dec << ',' << bytes << ',';
		if (range < manifest.ranges.size()) routing_trace << manifest.ranges[range].name << ',' << manifest.ranges[range].kind;
		else routing_trace << ",";
		routing_trace << ',' << (remote ? "remote" : "local") << ',' << setprecision(18) << time_ns()
		              << ',' << (mf->get_type() == WRITE_REQUEST ? 'W' : 'R') << '\n';
	}
	if (remote) {
		// Decimal GB/s equals bytes/ns. Preserve fractional service time across requests.
		link_free_ns = service_end;
		remote_queue.push_back(RemoteTransfer{mf, link_free_ns + remote_rtt_ns});
		++remote_outstanding;
		++pending[partition_id];
		++path_stats_.remote_accepted;
		path_stats_.remote_accepted_bytes += bytes;
		path_stats_.remote_high_water = max(path_stats_.remote_high_water, remote_outstanding);
		return true;
	}
	++path_stats_.local_accepted;
	path_stats_.local_accepted_bytes += bytes;
	path_stats_.local_high_water = max(path_stats_.local_high_water, path_stats_.local_accepted - path_stats_.local_completed);
	if (mf->get_type() == READ_REQUEST)
		reads[mf->get_addr()].push_back(mf);
	from_gpgpusim[partition_id].push_back(mf);
	return true;


}
void Ramulator::advance_time(unsigned m_id)
{

	if (req_stall){
		req_stall = false;
	}
	//if the return queue is not full, complete some accesses
	if(returned[m_id]<return_size &&  !from_ramulator_empty(m_id)){
		auto& pkt_q = from_ramulator.find(m_id)->second;
		mem_fetch* mf = pkt_q.front();
		if(mf){
			complete_path(mf);
			to_gpgpusim[m_id].push_back(mf);
			returned[m_id]++;
			pending[m_id]--;
			pkt_q.pop_front();
			if (!pkt_q.size()){
				from_ramulator.erase(m_id);
			}
		}
	}
	else if (returned[m_id] >= return_size && !from_ramulator_empty(m_id) &&
	         tracked.at(from_ramulator[m_id].front()).remote) {
		++path_stats_.remote_response_stalls;
	}


	bool accepted = true;
	// if scheduling queue is not full, send requestst to Ramulator
	while(pending[m_id]<sched_size && !from_gpgpusim_empty(m_id) /*avail[m_id] */&& !req_stall){
		if( !from_gpgpusim_empty(m_id) && pending[m_id]<sched_size){
			auto& pkt_q = from_gpgpusim.find(m_id)->second;
			mem_fetch* mf = pkt_q.front();
			if(mf){
				// L2 writebacks have no shader ID, but still consume DRAM bandwidth.
				int core = mf->get_sid() < m_num_cores ? mf->get_sid() : 0;
				if(mf->get_type() == READ_REQUEST ){
					ramulator::Request req(mf->get_addr(), ramulator::Request::Type::READ, read_cb_func, core);
					accepted = wrapper->send(req);
				}
				else if(mf->get_type() == WRITE_REQUEST){
					ramulator::Request req(mf->get_addr(), ramulator::Request::Type::WRITE, write_cb_func, core);
					accepted = wrapper->send(req);
				}else{accepted =true;}
				if(accepted){
					if(pending[mf->m_mid]<=0) pending[mf->m_mid]=1;
					else pending[mf->m_mid]++;
					pkt_q.pop_front();
					if (!pkt_q.size()){
						from_gpgpusim.erase(m_id);
					}
					if(mf->get_type() == WRITE_REQUEST){
						from_ramulator[mf->m_mid].push_back(mf);
					}

				}else{
					++path_stats_.local_backend_stalls;
					req_stall = true;			
				}
			}
		}
	}//while	
}
void Ramulator::readComplete(ramulator::Request& req){

	auto& pkt_q = reads.find(req.addr)->second;
	mem_fetch* mf = pkt_q.front();

	pkt_q.pop_front();
	if (!pkt_q.size())
		reads.erase(req.addr);
	from_ramulator[mf->m_mid].push_back(mf);
}


//This function actually never gets called because write accesses don't call the callback function!
void Ramulator::writeComplete(ramulator::Request& req){

	auto& pkt_q = writes.find(req.addr)->second;
	mem_fetch* mf = pkt_q.front();
	pkt_q.pop_front();
	if (!pkt_q.size())
		writes.erase(req.addr);
	from_ramulator[mf->m_mid].push_back(mf);

}

void Ramulator::finish(){
	wrapper->finish();
	Stats_ramulator::statlist.printall();
	print_path_stats();
	if (routing_trace.is_open()) {
		routing_trace.flush();
		if (!routing_trace) throw runtime_error("Failed writing memory routing trace");
	}
}

void Ramulator::tick(){
	const long double old_time = time_ns();
	++dram_ticks_;
	path_stats_.link_busy_ns += max(0.0L, min(time_ns(), link_free_ns) - old_time);
        wrapper->tick();
	while (!remote_queue.empty() && remote_queue.front().ready_ns <= time_ns()) {
		mem_fetch* mf = remote_queue.front().mf;
		from_ramulator[mf->m_mid].push_back(mf);
		remote_queue.pop_front();
	}
}
bool Ramulator::busy() const {
    if (!tracked.empty() || !remote_queue.empty() || wrapper->mem->pending_requests() != 0) return true;
    for (const auto& queue : to_gpgpusim) if (!queue.second.empty()) return true;
    return false;
}

long double Ramulator::time_ns() const { return dram_ticks_ * static_cast<long double>(wrapper->tCK); }

void Ramulator::complete_path(mem_fetch* mf) {
	const auto request = tracked.at(mf);
	if (request.remote) {
		assert(remote_outstanding);
		--remote_outstanding; // Credit transfers to the bounded GPU response queue.
		++path_stats_.remote_completed;
		path_stats_.remote_completed_bytes += request.bytes;
		const long double latency = time_ns() - request.arrival_ns;
		path_stats_.remote_latency_ns += latency;
		path_stats_.remote_max_latency_ns = max(path_stats_.remote_max_latency_ns, latency);
	} else {
		++path_stats_.local_completed;
		path_stats_.local_completed_bytes += request.bytes;
	}
	tracked.erase(mf);
}

void Ramulator::print_path_stats() const {
	ofstream out(path_stats_file);
	if (!out) throw runtime_error("Cannot open memory_path_stats: " + path_stats_file);
	out << setprecision(18);
#define PATH_STAT(name, value) out << "memory_path." name " " << (value) << '\n'
	PATH_STAT("dram_cycles", dram_ticks_);
	PATH_STAT("time_ns", time_ns());
	PATH_STAT("remote_enabled", remote_enabled);
	PATH_STAT("remote_bandwidth_gbs", remote_bw);
	PATH_STAT("remote_rtt_ns", remote_rtt_ns);
	PATH_STAT("remote_outstanding_limit", remote_limit);
	PATH_STAT("local_accepted_requests", path_stats_.local_accepted);
	PATH_STAT("local_completed_requests", path_stats_.local_completed);
	PATH_STAT("local_accepted_bytes", path_stats_.local_accepted_bytes);
	PATH_STAT("local_completed_bytes", path_stats_.local_completed_bytes);
	PATH_STAT("remote_accepted_requests", path_stats_.remote_accepted);
	PATH_STAT("remote_completed_requests", path_stats_.remote_completed);
	PATH_STAT("remote_accepted_bytes", path_stats_.remote_accepted_bytes);
	PATH_STAT("remote_completed_bytes", path_stats_.remote_completed_bytes);
	PATH_STAT("local_outstanding", path_stats_.local_accepted - path_stats_.local_completed);
	PATH_STAT("local_high_water", path_stats_.local_high_water);
	PATH_STAT("remote_outstanding", remote_outstanding);
	PATH_STAT("remote_high_water", path_stats_.remote_high_water);
	PATH_STAT("remote_service_queue", remote_queue.size());
	PATH_STAT("remote_ready_queue", remote_outstanding - remote_queue.size());
	uint64_t responses = 0;
	for (const auto& q : to_gpgpusim) responses += q.second.size();
	PATH_STAT("bridge_response_queue", responses);
	PATH_STAT("remote_credit_stall_attempts", path_stats_.remote_credit_stalls);
	PATH_STAT("remote_response_stall_partition_ticks", path_stats_.remote_response_stalls);
	PATH_STAT("local_backend_stall_attempts", path_stats_.local_backend_stalls);
	PATH_STAT("remote_link_busy_ns", path_stats_.link_busy_ns);
	PATH_STAT("remote_link_free_ns", link_free_ns);
	PATH_STAT("remote_latency_sum_ns", path_stats_.remote_latency_ns);
	PATH_STAT("remote_latency_max_ns", path_stats_.remote_max_latency_ns);
	PATH_STAT("remote_latency_mean_ns", path_stats_.remote_completed ? path_stats_.remote_latency_ns / path_stats_.remote_completed : 0);
	PATH_STAT("remote_achieved_gbs", time_ns() ? path_stats_.remote_completed_bytes / time_ns() : 0);
	PATH_STAT("local_achieved_gbs", time_ns() ? path_stats_.local_completed_bytes / time_ns() : 0);
#undef PATH_STAT
	for (const auto& r : manifest.ranges)
		out << "memory_range." << r.name << ' ' << r.local_requests << ' ' << r.local_bytes << ' '
		    << r.remote_requests << ' ' << r.remote_bytes << '\n';
	out.flush();
	if (!out) throw runtime_error("Failed writing memory_path_stats: " + path_stats_file);
}
bool Ramulator::from_ramulator_empty(int mid){
	return ( from_ramulator[mid].empty());
}
bool Ramulator::to_gpgpusim_empty(int mid){
	return (to_gpgpusim[mid].empty());
}
bool Ramulator::from_gpgpusim_empty(int mid){
	return (from_gpgpusim[mid].empty());	
}

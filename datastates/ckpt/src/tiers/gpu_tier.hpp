#ifndef __DATASTATES_GPU_TIER_HPP
#define __DATASTATES_GPU_TIER_HPP

#include "base_tier.hpp"
#include <cuda_runtime.h>
// gpu_tier_t 类，表示一个 GPU 层，继承自 base_tier_t
class gpu_tier_t : public base_tier_t {
    char* start_ptr_ = nullptr;
    atomic_queue_t flush_q;
    atomic_queue_t fetch_q;
    cudaStream_t flush_stream;
    cudaStream_t fetch_stream;
public:
    gpu_tier_t(int gpu_id, unsigned int num_threads, size_t total_size);
    ~gpu_tier_t() {
        wait_for_completion();
        is_active = false;
        flush_q.set_inactive();
        fetch_q.set_inactive();
    };
    void flush(mem_region_t* m);   // 将内存区域从 GPU 刷新到固定主机内存
    void fetch(mem_region_t* m);   // 从固定主机内存获取数据到 GPU
    void flush_io_();   // 执行实际的刷新 I/O 操作
    void fetch_io_();   // 执行实际的获取 I/O 操作
    void wait_for_completion();
};

#endif // __DATASTATES_GPU_TIER_HPP
#include "engine.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <fstream>
#include <filesystem>

namespace py = pybind11;

datastates_llm_t::datastates_llm_t(size_t host_cache_size, int gpu_id_, int rank_): gpu_id(gpu_id_), rank(rank_) {
    try {
        DBG("DataStates initing: GPU: " << gpu_id << ", host cache (MB): " << (host_cache_size >> 20));
        checkCuda(cudaSetDevice(gpu_id));
        is_active = true;
        int num_threads = 1;    // 初始原型中，设置线程数量为 1
        size_t gpu_cache = 0;   // 初始假设 GPU 内存不足以用于 checkpoint
        host_tier = new host_tier_t(gpu_id, num_threads, host_cache_size);
        gpu_tier = new gpu_tier_t(gpu_id, num_threads, gpu_cache);
        gpu_tier->set_successor_tier(host_tier);    // 设置 GPU 层的后续存储层为主机层
        
    } catch(std::exception& e) {
        FATAL("Standard exception caught in datastates init: " << e.what());
    }
}
// 保存（检查点）数据到磁盘或CPU内存，支持 torch::Tensor 和 py::bytes
void datastates_llm_t::ckpt_tensor(int version, py::object data, const std::uint64_t size, const std::uint64_t file_offset, std::string path) {
    try {
        uint64_t uid = local_uid++; // 为每个数据分配唯一 ID
        DBG("Going to checkpoint data of UID " << uid << " and size " << size << " at offset " << file_offset << " to " << path);

        if (py::isinstance<torch::Tensor>(data)) {
            // 处理 torch::Tensor 类型
            torch::Tensor t = py::cast<torch::Tensor>(data);
            if (t.device().is_cuda()) {
                assert((t.device().is_cuda() && t.device().index() == gpu_id) && "Tensor not on the same GPU as ckpt engine");
                mem_region_t* m = new mem_region_t(version, uid, static_cast<char *>(t.data_ptr()), size, file_offset, path, GPU_TIER);
                gpu_tier->flush(m); // 将 GPU 张量数据刷新到主机层
                return;
            }
            // 处理 CPU 张量
            mem_region_t* m = new mem_region_t(version, uid, static_cast<char *>(t.data_ptr()), size, file_offset, path, HOST_PINNED_TIER);
            host_tier->flush(m); // 将数据刷新到磁盘
            return;
        } else if (py::isinstance<py::bytes>(data)) {
            // 处理 py::bytes 类型（压缩数据）
            std::string bytes_data = py::cast<std::string>(data); // 将 py::bytes 转换为 std::string
            if (bytes_data.size() != size) {
                FATAL("Size mismatch: provided size " << size << ", actual bytes size " << bytes_data.size());
            }
            
            // 确保目标目录存在
            std::filesystem::path file_path(path);
            std::filesystem::create_directories(file_path.parent_path());

            // 打开文件写入
            std::ofstream file(path, std::ios::binary | std::ios::out);
            if (!file.is_open()) {
                FATAL("Failed to open file for writing: " << path);
            }
            file.seekp(file_offset);
            file.write(bytes_data.data(), bytes_data.size());
            file.close();
            DBG("Successfully wrote " << bytes_data.size() << " bytes to " << path << " at offset " << file_offset);
            return;
        } else {
            FATAL("Unsupported data type: must be torch::Tensor or bytes");
        }
    } catch (std::exception &e) {
        FATAL("Exception caught in ckpt_tensor: " << e.what());
    }
}

// 从磁盘或CPU内存恢复数据,支持 torch::Tensor 和 py::bytes
void datastates_llm_t::restore_tensor(int version, py::object data, const std::uint64_t size, const std::uint64_t file_offset, std::string path) {
    try {
        uint64_t uid = local_uid++;
        DBG("Going to restore from " << path << " data of size " << size << " at file offset " << file_offset);

        if (py::isinstance<torch::Tensor>(data)) {
            // 处理 torch::Tensor 类型
            torch::Tensor t = py::cast<torch::Tensor>(data);
            if (t.device().is_cuda()) {
                FATAL("Restoring GPU tensor is not yet supported");
            }
            mem_region_t* m = new mem_region_t(version, uid, static_cast<char *>(t.data_ptr()), size, file_offset, path, HOST_PINNED_TIER);
            host_tier->fetch(m); // 从磁盘中获取数据到CPU内存
            return;
        } else if (py::isinstance<py::bytes>(data)) {
            // 处理 py::bytes 类型（压缩数据）
            std::ifstream file(path, std::ios::binary);
            if (!file.is_open()) {
                FATAL("Failed to open file for reading: " << path);
            }
            file.seekg(file_offset);
            std::vector<char> bytes_data(size);
            file.read(bytes_data.data(), size);
            if (!file) {
                FATAL("Failed to read " << size << " bytes from " << path << " at offset " << file_offset);
            }
            file.close();
            // 将读取的数据转换为 py::bytes 返回
            py::bytes result(bytes_data.data(), bytes_data.size());
            // 将结果存储到传入的 py::object（假设它是可写的）
            data.attr("assign")(result); // 使用 Python 的 assign 方法更新 data
            DBG("Successfully read " << size << " bytes from " << path << " at offset " << file_offset);
            return;
        } else {
            FATAL("Unsupported data type: must be torch::Tensor or bytes");
        }
    } catch (std::exception &e) {
        FATAL("Exception caught in restore_tensor: " << e.what());
    }
}
// 等待GPU->CPU传输完成
void datastates_llm_t::wait() {
    try {
        gpu_tier->wait_for_completion();
    }  catch (std::exception &e) {
        FATAL("Exception caught in wait D2H." << e.what());
    }
}

void datastates_llm_t::shutdown() {
    try {
        delete gpu_tier;
        delete host_tier;
        return;
    } catch (std::exception &e) {
        FATAL("Exception caught in shutdown." << e.what());
    }
}

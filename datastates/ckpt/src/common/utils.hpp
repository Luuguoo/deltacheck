#ifndef __DATASTATES_UTILS_HPP
#define __DATASTATES_UTILS_HPP
#include <iostream>
#include <cuda_runtime.h>
#include <chrono>
// CUDA 错误检查宏，包装 cuda 函数调用，并在出错时打印错误信息和退出程序
#define checkCuda(ans) { checkCudaFunc((ans), __FILE__, __LINE__); }
inline void checkCudaFunc(cudaError_t code, const char *file, int line, bool abort=true) {
   if (code != cudaSuccess) {
      fprintf(stderr,"========= GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
      if (abort) exit(code);
   }
}
// 日志输出宏，记录文件、行号和函数名
#define MESSAGE(level, message) std::cout << "[" << __FILE__ << ":" << __LINE__ << ":" << __FUNCTION__ << "] " << message << std::endl
// #define MESSAGE(level, message) py::print("[", __FILE__, ":", __LINE__, ":", __FUNCTION__, "] ", message)
// 致命错误日志输出宏，打印错误并终止程序
#define FATAL(message) {\
    MESSAGE("FATAL", message);\
    std::abort(); \
}

// #define __PROFILE 性能计时
#ifndef __PROFILE    // 如果 __PROFILE 未定义，计时宏为空实现
    #define TIMER_START(t) {}
    #define TIMER_STOP(t, m, s) {}
    #define DBG(m) {}
#else
    static auto beginning = std::chrono::steady_clock::now();   // 启动一个通用的计时器，用于统计从程序启动到现在的时间
    #define TIMER_START(timer) auto timer = std::chrono::steady_clock::now();    // 启动计时器，记录当前时间
    #define TIMER_STOP(timer, message, size) {\ // 停止计时器，计算并输出经过的时间和吞吐量
        auto now = std::chrono::steady_clock::now();\
        auto d = std::chrono::duration_cast<std::chrono::nanoseconds>(now - timer).count(); \
        auto t = std::chrono::duration_cast<std::chrono::seconds>(now - beginning).count();\
        std::cout << "[BENCHMARK " << t << "] [" << __FILE__ << ":" << __LINE__ << ":" \
            << __FUNCTION__ << "] [time elapsed: " << d << " ns] " << message \
            << " [THRU: " << (double)((double)size/(double)d) << "]" << std::endl; \
    }
    #define DBG(message) MESSAGE("DEBUG", message)
#endif

#endif //__DATASTATES_UTILS_HPP
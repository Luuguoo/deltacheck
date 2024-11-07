#ifndef __DATASTATES_ATOMIC_QUEUE_HPP
#define __DATASTATES_ATOMIC_QUEUE_HPP

#include "mem_region.hpp"
#include "defs.hpp"
#include "utils.hpp"
#include <mutex>
#include <atomic>
#include <condition_variable>

// atomic_queue_t 类用于管理一个线程安全的队列，支持多个线程同时访问。
// 队列中的元素是指向 mem_region_t 的指针。
// 通过互斥锁和条件变量确保线程安全和同步。
class atomic_queue_t {
    std::deque<mem_region_t*> q;
    std::mutex mtx;
    std::condition_variable cv;
    std::atomic<bool> is_active = true;
public:
    atomic_queue_t() {};
    ~atomic_queue_t() {};
    void push(mem_region_t* src) {  //向队列尾部添加元素
        std::unique_lock<std::mutex> lck(mtx);
        q.push_back(src);
        lck.unlock();
        cv.notify_all();
    };
    mem_region_t* get_front() {     //返回队列头部元素，但不删除
        std::unique_lock<std::mutex> lck(mtx);
        mem_region_t* e = q.front();
        lck.unlock();
        cv.notify_all();
        return e;
    };
    void pop() {    //删除队列头部元素
        std::unique_lock<std::mutex> lck(mtx);
        q.pop_front();
        lck.unlock();
        cv.notify_all();
    };
    void wait_for_completion() {    //等待队列为空，用于等待所有任务完成
        std::unique_lock<std::mutex> lck(mtx);
        while(q.size() > 0)
            cv.wait(lck);
        lck.unlock();
        cv.notify_all();
    }
    void set_inactive() {   // 设置队列为非活动状态，并通知所有等待线程
        std::unique_lock<std::mutex> lck(mtx);
        is_active = false;
        lck.unlock();
        cv.notify_all();
    };
    bool wait_for_item() {  // 等待新元素到来，如果队列为空且仍然处于活动状态则阻塞等待
        std::unique_lock<std::mutex> lck(mtx);
        while(q.empty() && is_active)
            cv.wait(lck);
        lck.unlock();
        cv.notify_all();
        return is_active;
    };
};

#endif //__DATASTATES_ATOMIC_QUEUE_HPP
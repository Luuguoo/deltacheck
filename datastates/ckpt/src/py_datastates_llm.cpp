#include <torch/extension.h>
#include "engine.hpp"
#include <pybind11/iostream.h>
// 实现了 datastates_llm_t 类的 Python 接口
namespace py = pybind11;
// PYBIND11_MODULE(_datastates, m) {
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {  // 定义了一个名为 TORCH_EXTENSION_NAME 的 Python 模块
    m.doc() = R"pbdoc(
        DataStates-LLM
        -----------------------
        .. currentmodule:: datastates
        .. autosummary::
           :toctree: _generate
           ckpt_tensor
           restore_tensor
           wait
           shutdown
    )pbdoc";

    py::class_<datastates_llm_t>(m, "handle")   // 将datastates_llm_t类绑定到Python，并将该类的Python名称设为handle。
        .def(py::init<const size_t, int, int>()) //绑定构造函数
        .def("ckpt_tensor", &datastates_llm_t::ckpt_tensor, py::arg("version"), py::arg("data"), py::arg("size"), py::arg("file_offset"), py::arg("path"))
        .def("restore_tensor", &datastates_llm_t::restore_tensor, py::arg("version"), py::arg("data"), py::arg("size"), py::arg("file_offset"), py::arg("path"))
        //.def("ckpt_tensor", &datastates_llm_t::ckpt_tensor, py::call_guard<py::gil_scoped_release>())
        //.def("restore_tensor", &datastates_llm_t::restore_tensor, py::call_guard<py::gil_scoped_release>())
        .def("wait", &datastates_llm_t::wait, py::call_guard<py::gil_scoped_release>())
        .def("shutdown", &datastates_llm_t::shutdown);
}
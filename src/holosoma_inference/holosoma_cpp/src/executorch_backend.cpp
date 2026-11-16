// ExecuTorch execution of a .pte program, as written by holosoma's export_policy_as_pte.
//
// Only compiled with HOLOSOMA_WITH_EXECUTORCH. A .pte carries its own signature, so unlike the
// TensorRT backend no .onnx is needed beside it: shapes come from the program, and tensor names and
// metadata from its `signature` method, a JSON string written at export time.
#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>
#include <executorch/extension/threadpool/threadpool_guard.h>
#include <executorch/runtime/core/exec_aten/util/dim_order_util.h>

#include <cstring>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>

#include "holosoma_cpp/model_signature.hpp"

namespace holosoma {
namespace {

using namespace executorch::extension;
using namespace executorch::runtime;

// executorch::runtime::TensorInfo, spelled out: holosoma::TensorInfo is the one in scope.
std::vector<int64_t> tensor_shape(Result<executorch::runtime::TensorInfo> meta, const std::string& what) {
  if (!meta.ok()) throw std::runtime_error(what + " is not a tensor");
  if (meta->scalar_type() != executorch::aten::ScalarType::Float) throw std::runtime_error(what + " must be float32");
  if (!meta->device().is_cpu())
    throw std::runtime_error(what + " is on a GPU; export the program with CPU inputs and outputs");
  if (!is_contiguous_dim_order(meta->dim_order().data(), meta->dim_order().size()))
    throw std::runtime_error(what + " is not contiguous; export the program with contiguous inputs and outputs");
  return {meta->sizes().begin(), meta->sizes().end()};
}

// ExecuTorch's CUDA backend keeps its weights in a data file, which the exporter puts beside the program.
std::vector<std::string> data_files(const std::string& path) {
  const auto data = std::filesystem::path(path).replace_extension(".ptd");
  if (std::filesystem::exists(data)) return {data.string()};
  return {};
}

class ExecuTorchBackend final : public ModelBackend {
 public:
  ExecuTorchBackend(const std::string& path, ModelSignature& signature) : path_(path), module_(path, data_files(path)) {
    // ExecuTorch's thread pool cannot be sized from here, and on these tiny MLPs it only adds wake-up
    // jitter, so XNNPACK, which binds the pool at load, runs on the caller.
    threadpool::NoThreadPoolGuard single_threaded;
    // Module's default, minimal verification lets some damaged .pte files crash the process. A .ptd has no such check.
    Error error = module_.load(Program::Verification::InternalConsistency);
    if (error == Error::Ok) error = module_.load_forward();
    if (error != Error::Ok) {
      throw std::runtime_error("Failed to load ExecuTorch program " + path + ": " + to_string(error) +
                               (error == Error::NotFound ? " (a delegate or data file it needs is missing)" : ""));
    }
    const auto meta = module_.method_meta("forward");
    const auto blob = module_.execute("signature");
    if (!blob.ok() || blob->size() != 1 || !blob->front().isString())
      throw std::runtime_error(path + " has no 'signature' method; export it with export_policy_as_pte");
    const std::string_view text = blob->front().toString();
    std::vector<std::string> input_names;
    std::vector<std::string> output_names;
    try {
      const auto json = nlohmann::json::parse(text.begin(), text.end());
      input_names = json.at("inputs").get<std::vector<std::string>>();
      output_names = json.at("outputs").get<std::vector<std::string>>();
      signature.metadata = json.at("metadata").get<std::map<std::string, std::string>>();
    } catch (const nlohmann::json::exception& e) {
      throw std::runtime_error(path + ": malformed signature (" + e.what() + ")");
    }
    if (input_names.size() != meta->num_inputs() || output_names.size() != meta->num_outputs())
      throw std::runtime_error(path +
                               ": the signature names a different number of inputs or outputs than the program has");
    // OnnxModel keeps one buffer per name, so a repeated name makes 2 tensors share it or use freed memory.
    const auto unique = [](const std::vector<std::string>& names) {
      return std::set<std::string>(names.begin(), names.end()).size() == names.size();
    };
    if (!unique(input_names) || !unique(output_names))
      throw std::runtime_error(path + ": the signature names an input or an output twice");
    for (size_t i = 0; i < input_names.size(); ++i) {
      signature.inputs.push_back(
          {input_names[i], tensor_shape(meta->input_tensor_meta(i), path + " input '" + input_names[i] + "'")});
    }
    for (size_t i = 0; i < output_names.size(); ++i) {
      signature.outputs.push_back(
          {output_names[i], tensor_shape(meta->output_tensor_meta(i), path + " output '" + output_names[i] + "'")});
      if (!meta->output_tensor_meta(i)->is_memory_planned())
        throw std::runtime_error(path + " output '" + output_names[i] + "' has no planned memory");
    }

    std::set<std::string> delegates;
    for (size_t i = 0; i < meta->num_backends(); ++i) delegates.insert(*meta->get_backend_name(i));
    provider_ = "ExecuTorch";
    for (const auto& name : delegates) provider_ += " " + name;
  }

  void bind(const std::vector<std::pair<const TensorInfo*, float*>>& inputs,
            const std::vector<std::pair<const TensorInfo*, float*>>& outputs) override {
    for (const auto& [info, host] : inputs) {
      tensors_.push_back(
          make_tensor_ptr(std::vector<executorch::aten::SizesType>(info->shape.begin(), info->shape.end()), host));
      args_.emplace_back(tensors_.back());
    }
    // Outputs live in the program's planned memory, which set_output cannot replace, so run() copies them out.
    for (const auto& [info, host] : outputs) outputs_.push_back({host, static_cast<size_t>(info->element_count())});
  }

  void run() override {
    threadpool::NoThreadPoolGuard single_threaded;
    const auto result = module_.forward(args_);
    if (!result.ok())
      throw std::runtime_error("ExecuTorch inference failed for " + path_ + ": " + to_string(result.error()));
    for (size_t i = 0; i < outputs_.size(); ++i) {
      const auto& tensor = result->at(i).toTensor();
      if (static_cast<size_t>(tensor.numel()) != outputs_[i].count)
        throw std::runtime_error("ExecuTorch output " + std::to_string(i) + " of " + path_ + " has an unexpected size");
      std::memcpy(outputs_[i].host, tensor.const_data_ptr<float>(), outputs_[i].count * sizeof(float));
    }
  }

  const char* provider() const override { return provider_.c_str(); }

 private:
  struct Output {
    float* host = nullptr;
    size_t count = 0;
  };

  std::string path_;
  Module module_;
  std::string provider_;
  std::vector<TensorPtr> tensors_;
  std::vector<EValue> args_;
  std::vector<Output> outputs_;
};

}  // namespace

std::unique_ptr<ModelBackend> make_executorch_backend(const std::string& path, ModelSignature& signature) {
  return std::make_unique<ExecuTorchBackend>(path, signature);
}

}  // namespace holosoma

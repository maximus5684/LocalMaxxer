// Offline numerical oracle for generate.py's synthetic GGUF, using llama.cpp b13713.
// Usage: logits CPU_BACKEND_SO FIXTURE.gguf TOKEN_ID [TOKEN_ID ...]
// Each row predicts the next token after consuming the supplied token at position.
#include "llama.h"
#include "ggml-backend.h"

#include <charconv>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
constexpr int context_size = 256;

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

struct Backend {
    Backend() { llama_backend_init(); }
    ~Backend() { llama_backend_free(); }
};

void evaluate(const char * backend_path, const char * model_path,
              const std::vector<llama_token> & tokens) {
    Backend backend;
    require(ggml_backend_load(backend_path) != nullptr, "cannot load CPU backend");
    require(ggml_backend_dev_count() == 1 &&
            ggml_backend_dev_type(ggml_backend_dev_get(0)) == GGML_BACKEND_DEVICE_TYPE_CPU,
            "expected exactly one CPU device");

    ggml_backend_dev_t devices[] = {nullptr}; // Empty offload device list.
    auto model_params = llama_model_default_params();
    model_params.devices = devices;
    model_params.n_gpu_layers = 0;
    // Keep the oracle useful within a bounded memory cgroup even for Q2_K:
    // the optional CPU repack buffer is not a memory map of the model.
    model_params.load_mode = LLAMA_LOAD_MODE_MMAP;
    model_params.use_extra_bufts = false;
    model_params.check_tensors = true;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(model_path, model_params), llama_model_free);
    require(model != nullptr, "cannot load model");
    const auto * vocab = llama_model_get_vocab(model.get());
    require(vocab != nullptr, "missing vocabulary");
    const int n_vocab = llama_vocab_n_tokens(vocab);
    require(n_vocab > 0, "empty vocabulary");
    for (const auto token : tokens) {
        require(token >= 0 && token < n_vocab, "token ID outside vocabulary");
    }

    auto params = llama_context_default_params();
    params.n_ctx = context_size;
    params.n_batch = 1;
    params.n_ubatch = 1;
    params.n_seq_max = 1;
    params.n_threads = 1;
    params.n_threads_batch = 1;
    params.type_k = GGML_TYPE_F32;
    params.type_v = GGML_TYPE_F32;
    params.offload_kqv = false;
    params.op_offload = false;
    params.embeddings = false;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), params), llama_free);
    require(ctx != nullptr, "cannot allocate context");
    require(tokens.size() <= llama_n_ctx_seq(ctx.get()), "input exceeds context");
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    require(batch != nullptr, "cannot allocate batch");

    // Buffer the complete document so a failed decode cannot emit valid partial JSON.
    std::ostringstream json;
    json.imbue(std::locale::classic());
    json << std::setprecision(std::numeric_limits<float>::max_digits10);
    json << "{\"n_vocab\":" << n_vocab << ",\"rows\":[\n";
    for (size_t i = 0; i < tokens.size(); ++i) {
        const auto pos = static_cast<llama_pos>(i);
        llama_batch_ext_clear(batch.get());
        require(llama_batch_ext_add_token(batch.get(), 0, tokens[i]) == 0,
                "cannot add token at position " + std::to_string(i));
        require(llama_batch_ext_set_pos(batch.get(), 0, &pos), "cannot set position");
        require(llama_batch_ext_set_output_logits(batch.get(), 0, true), "cannot request logits");
        const int status = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
        require(status == 0, "decode failed at position " + std::to_string(i) +
                             " (status " + std::to_string(status) + ")");
        const float * logits = llama_get_logits_ith(ctx.get(), 0);
        require(logits != nullptr, "missing logits at position " + std::to_string(i));
        if (i != 0) {
            json << ",\n";
        }
        json << "{\"position\":" << i << ",\"token_id\":" << tokens[i] << ",\"logits\":[";
        for (int j = 0; j < n_vocab; ++j) {
            require(std::isfinite(logits[j]), "non-finite logit at position " + std::to_string(i));
            if (j != 0) {
                json << ',';
            }
            json << logits[j];
        }
        json << "]}";
    }
    json << "\n]}\n";
    require(json.good(), "cannot buffer JSON");
    std::cout << json.str() << std::flush;
    require(std::cout.good(), "cannot write JSON");
}
} // namespace

int main(int argc, char ** argv) {
    try {
        require(argc >= 4 && argc - 3 <= context_size,
                "usage: logits CPU_BACKEND_SO FIXTURE.gguf TOKEN_ID [TOKEN_ID ...] (1-256 IDs)");
        std::vector<llama_token> tokens;
        for (int i = 3; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            llama_token token = 0;
            const auto result = std::from_chars(arg.data(), arg.data() + arg.size(), token);
            require(result.ec == std::errc{} && result.ptr == arg.data() + arg.size() && token >= 0,
                    "invalid token ID: " + std::string(arg));
            tokens.push_back(token);
        }
        evaluate(argv[1], argv[2], tokens);
    } catch (const std::exception & error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    return 0;
}

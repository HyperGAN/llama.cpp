#include "llama-adapter.h"

#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include <map>
#include <cassert>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <sstream>
#include <stdexcept>

// vec

ggml_tensor * llama_adapter_cvec::tensor_for(int il) const {
    if (il < 0 || il < layer_start || il > layer_end || (size_t) il >= tensors.size()) {
        return nullptr;
    }

    return tensors[il];
}

ggml_tensor * llama_adapter_cvec::apply_to(ggml_context * ctx, ggml_tensor * cur, int  il) const {
    ggml_tensor * layer_dir = tensor_for(il);
    if (layer_dir != nullptr) {
        cur = ggml_add(ctx, cur, layer_dir);
    }

    return cur;
}

bool llama_adapter_cvec::init(const llama_model & model) {
    const auto & hparams = model.hparams;

    GGML_ASSERT(tensors.empty());
    GGML_ASSERT(ctxs.empty());
    GGML_ASSERT(bufs.empty());

    // create a context for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ hparams.n_layer()*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map[buft] = ctx;
            ctxs.emplace_back(ctx);

            return ctx;
        }

        return it->second;
    };

    // make tensors
    tensors.reserve(hparams.n_layer());
    tensors.push_back(nullptr); // there's never a tensor for layer 0
    for (size_t il = 1; il < hparams.n_layer(); il++) {
        ggml_backend_buffer_type_t buft = model.select_buft(il);
        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate context for control vector\n", __func__);
            return false;
        }
        ggml_tensor * tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
        tensors.push_back(tensor);
    }

    // allocate tensors / buffers and zero
    bufs.reserve(ctx_map.size());
    for (auto it : ctx_map) {
        ggml_backend_buffer_type_t buft = it.first;
        ggml_context * ctx = it.second;
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for control vector\n", __func__);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        bufs.emplace_back(buf);
    }

    return true;
}

bool llama_adapter_cvec::apply(
        const llama_model & model,
        const float * data,
        size_t len,
        int32_t n_embd,
        int32_t il_start,
        int32_t il_end) {
    const auto & hparams = model.hparams;

    if (data == nullptr) {
        // disable the current control vector (but leave allocated for later)
        layer_start = -1;
        layer_end   = -1;
        return true;
    }

    if (n_embd != (int) hparams.n_embd) {
        LLAMA_LOG_ERROR("%s: control vector n_embd does not match model\n", __func__);
        return false;
    }

    if (tensors.empty()) {
        if (!init(model)) {
            return false;
        }
    }

    layer_start = il_start;
    layer_end   = il_end;

    for (size_t il = 1; il < hparams.n_layer(); il++) {
        assert(tensors[il] != nullptr);

        const size_t off = n_embd * (il - 1); // buffer doesn't have data for layer 0, since it's never present
        if (off + n_embd <= len) {
            ggml_backend_tensor_set(tensors[il], data + off, 0, n_embd * ggml_element_size(tensors[il]));
        }
    }

    return true;
}

// lora

llama_adapter_lora_weight * llama_adapter_lora::get_weight(ggml_tensor * w) {
    const std::string name(w->name);

    const auto pos = ab_map.find(name);
    if (pos != ab_map.end()) {
        return &pos->second;
    }

    return nullptr;
}

static void llama_adapter_lora_init_impl(llama_model & model, FILE * file, llama_adapter_lora & adapter) {
    ggml_context * ctx_init;
    gguf_init_params meta_gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ &ctx_init,
    };

    gguf_context_ptr ctx_gguf { gguf_init_from_file_ptr(file, meta_gguf_params) };
    if (!ctx_gguf) {
        throw std::runtime_error("failed to load lora adapter from file");
    }

    ggml_context_ptr ctx { ctx_init };

    // must come after gguf_init_from_file_ptr, the llama_file constructor moves the file position
    llama_file gguf_file(file);

    // check metadata
    {
        const gguf_context * gguf_ctx = ctx_gguf.get();

        LLAMA_LOG_INFO("%s: Dumping metadata keys/values.\n", __func__);

        // get metadata as string
        for (int i = 0; i < gguf_get_n_kv(gguf_ctx); i++) {
            gguf_type type = gguf_get_kv_type(gguf_ctx, i);
            const std::string type_name =
                type == GGUF_TYPE_ARRAY
                ? format("%s[%s,%zu]", gguf_type_name(type), gguf_type_name(gguf_get_arr_type(gguf_ctx, i)), gguf_get_arr_n(gguf_ctx, i))
                : gguf_type_name(type);
            const char * name = gguf_get_key(gguf_ctx, i);
            const size_t MAX_VALUE_LEN = 40;
            const std::string value = gguf_kv_to_str(gguf_ctx, i, MAX_VALUE_LEN);

            if (type != GGUF_TYPE_ARRAY) {
                adapter.gguf_kv.emplace(name, value);
            }

            std::string print_value = value.size() > MAX_VALUE_LEN ? format("%s...", value.substr(0, MAX_VALUE_LEN - 3).c_str()) : value;
            replace_all(print_value, "\n", "\\n");

            LLAMA_LOG_INFO("%s: - kv %3d: %42s %-16s = %s\n", __func__, i, name, type_name.c_str(), print_value.c_str());
        }

        auto get_kv_str = [&](const std::string & key) -> std::string {
            int id = gguf_find_key(gguf_ctx, key.c_str());
            return id < 0 ? "" : std::string(gguf_get_val_str(gguf_ctx, id));
        };
        auto get_kv_f32 = [&](const std::string & key) -> float {
            int id = gguf_find_key(gguf_ctx, key.c_str());
            return id < 0 ? 0.0f : gguf_get_val_f32(gguf_ctx, id);
        };
        LLM_KV llm_kv = LLM_KV(LLM_ARCH_UNKNOWN);

        auto general_type = get_kv_str(llm_kv(LLM_KV_GENERAL_TYPE));
        if (general_type != "adapter") {
            throw std::runtime_error("expect general.type to be 'adapter', but got: " + general_type);
        }

        auto general_arch_str = get_kv_str(llm_kv(LLM_KV_GENERAL_ARCHITECTURE));
        auto general_arch = llm_arch_from_string(general_arch_str);
        if (general_arch != model.arch) {
            throw std::runtime_error("model arch and LoRA arch mismatch");
        }

        auto adapter_type = get_kv_str(llm_kv(LLM_KV_ADAPTER_TYPE));
        if (adapter_type != "lora") {
            throw std::runtime_error("expect adapter.type to be 'lora', but got: " + adapter_type);
        }

        adapter.alpha = get_kv_f32(llm_kv(LLM_KV_ADAPTER_LORA_ALPHA));

        // parse alora invocation sequence vector
        const auto & key = llm_kv(LLM_KV_ADAPTER_ALORA_INVOCATION_TOKENS);
        const int kid = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (kid >= 0) {
            if (gguf_get_kv_type(ctx_gguf.get(), kid) != GGUF_TYPE_ARRAY) {
                throw std::runtime_error("invalid gguf type for " + key);
            }
            const auto arr_type = gguf_get_arr_type(ctx_gguf.get(), kid);
            if (arr_type != GGUF_TYPE_UINT32) {
                throw std::runtime_error("invalid gguf element type for " + key);
            }
            const size_t seq_len = gguf_get_arr_n(ctx_gguf.get(), kid);
            const void * data = gguf_get_arr_data(ctx_gguf.get(), kid);
            adapter.alora_invocation_tokens.resize(seq_len);
            std::copy(
                (const llama_token *)data,
                (const llama_token *)data + seq_len,
                adapter.alora_invocation_tokens.begin());
        }
    }

    int n_tensors = gguf_get_n_tensors(ctx_gguf.get());

    // contexts for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            // add a new context
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * buft_ctx = ggml_init(params);
            if (!buft_ctx) {
                return nullptr;
            }
            ctx_map[buft] = buft_ctx;
            adapter.ctxs.emplace_back(buft_ctx);
            return buft_ctx;
        };
        return it->second;
    };

    // bundle lora_a and lora_b into pairs
    std::map<std::string, llama_adapter_lora_weight> ab_map;
    auto str_endswith = [](const std::string & str, const std::string & suffix) {
        return str.size() >= suffix.size() && str.compare(str.size()-suffix.size(), suffix.size(), suffix) == 0;
    };

    for (ggml_tensor * cur = ggml_get_first_tensor(ctx.get()); cur; cur = ggml_get_next_tensor(ctx.get(), cur)) {
        std::string name(cur->name);
        if (str_endswith(name, ".lora_a")) {
            replace_all(name, ".lora_a", "");
            if (ab_map.find(name) == ab_map.end()) {
                ab_map[name] = llama_adapter_lora_weight(cur, nullptr);
            } else {
                ab_map[name].a = cur;
            }
        } else if (str_endswith(name, ".lora_b")) {
            replace_all(name, ".lora_b", "");
            if (ab_map.find(name) == ab_map.end()) {
                ab_map[name] = llama_adapter_lora_weight(nullptr, cur);
            } else {
                ab_map[name].b = cur;
            }
        } else if (str_endswith(name, "_norm.weight")) {
            // TODO: add support for norm vector
            // for now, we don't really care because most adapters still work fine without it
            continue;
        } else {
            throw std::runtime_error("LoRA tensor '" + name + "' has unexpected suffix");
        }
    }

    // get extra buffer types of the CPU
    // TODO: a more general solution for non-CPU extra buft should be implemented in the future
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12593#pullrequestreview-2718659948
    std::vector<ggml_backend_buffer_type_t> buft_extra;
    {
        auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!cpu_dev) {
            throw std::runtime_error(format("%s: no CPU backend found", __func__));
        }
        auto * cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);

        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts");

        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(cpu_dev);
            while (extra_bufts && *extra_bufts) {
                buft_extra.emplace_back(*extra_bufts);
                ++extra_bufts;
            }
        }
    }

    // add tensors
    for (auto & it : ab_map) {
        const std::string & name = it.first;
        llama_adapter_lora_weight & w = it.second;
        bool is_token_embd = str_endswith(name, "token_embd.weight");

        if (!w.a || !w.b) {
            throw std::runtime_error("LoRA tensor pair for '" + name + "' is missing one component");
        }

        // device buft and device ctx
        const auto * model_tensor = model.get_tensor(name.c_str());
        if (!model_tensor) {
            throw std::runtime_error("LoRA tensor '" + name + "' does not exist in base model (hint: maybe wrong base model?)");
        }
        // build_lora_mm feeds a folded weight's LoRA delta the primal input, so folded matmul weights are fine;
        // a latent lookup table (token_embd, also the head when the output is tied) stores rotated rows, refuse it
        if (model.hdmd.inverse_blocks.count(name)) {
            throw std::runtime_error("LoRA tensor '" + name + "' targets a prism.hadamard latent lookup table, which is not supported");
        }

        auto * buft = ggml_backend_buffer_get_type(model_tensor->buffer);

        // do not load loras to extra buffer types (i.e. bufts for repacking) -> use the CPU in that case
        for (auto & ex : buft_extra) {
            if (ex == buft) {
                LLAMA_LOG_WARN("%s: lora for '%s' cannot use buft '%s', fallback to CPU\n", __func__, model_tensor->name, ggml_backend_buft_name(buft));

                auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
                if (!cpu_dev) {
                    throw std::runtime_error(format("%s: no CPU backend found", __func__));
                }
                buft = ggml_backend_dev_buffer_type(cpu_dev);

                break;
            }
        }

        LLAMA_LOG_DEBUG("%s: lora for '%s' -> '%s'\n", __func__, model_tensor->name, ggml_backend_buft_name(buft));

        ggml_context * dev_ctx = ctx_for_buft(buft);
        // validate tensor shape
        if (is_token_embd) {
            // expect B to be non-transposed, A and B are flipped; see llm_build_inp_embd()
            if (model_tensor->ne[0] != w.b->ne[1] || model_tensor->ne[1] != w.a->ne[1]) {
                throw std::runtime_error("tensor '" + name + "' has incorrect shape (hint: maybe wrong base model?)");
            }
        } else {
            if (model_tensor->ne[0] != w.a->ne[0] || model_tensor->ne[1] != w.b->ne[1]) {
                throw std::runtime_error("tensor '" + name + "' has incorrect shape (hint: maybe wrong base model?)");
            }
            if (w.a->ne[1] != w.b->ne[0]) {
                throw std::runtime_error("lora_a tensor is not transposed (hint: adapter from \"finetune\" example is no longer supported)");
            }
        }

        // save tensor to adapter
        ggml_tensor * tensor_a = ggml_dup_tensor(dev_ctx, w.a);
        ggml_tensor * tensor_b = ggml_dup_tensor(dev_ctx, w.b);
        ggml_set_name(tensor_a, w.a->name);
        ggml_set_name(tensor_b, w.b->name);
        adapter.ab_map[name] = llama_adapter_lora_weight(tensor_a, tensor_b);
    }

    // allocate tensors / buffers and zero
    {
        adapter.ctxs.reserve(ctx_map.size());
        adapter.bufs.reserve(ctx_map.size());
        for (auto & it : ctx_map) {
            ggml_backend_buffer_type_t buft = it.first;
            ggml_context * ctx_dev = it.second;
            ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(ctx_dev, buft) };
            if (!buf) {
                throw std::runtime_error("failed to allocate buffer for lora adapter\n");
            }
            LLAMA_LOG_INFO("%s: %10s LoRA buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf.get()), ggml_backend_buffer_get_size(buf.get())/1024.0/1024.0);
            adapter.bufs.emplace_back(std::move(buf));
        }
    }

    // set tensor data
    {
        std::vector<uint8_t> read_buf;
        auto set_tensor = [&](ggml_tensor * orig, ggml_tensor * dev) {
            const size_t offs = gguf_get_data_offset(ctx_gguf.get()) + gguf_get_tensor_offset(ctx_gguf.get(), gguf_find_tensor(ctx_gguf.get(), orig->name));
            const size_t size = ggml_nbytes(orig);
            if (offs + size < offs || offs + size > gguf_file.size()) {
                throw std::runtime_error(format("LoRA tensor '%s' data is not within the file bounds, file is corrupted or incomplete", orig->name));
            }
            read_buf.resize(size);
            gguf_file.seek(offs, SEEK_SET);
            gguf_file.read_raw(read_buf.data(), size);
            ggml_backend_tensor_set(dev, read_buf.data(), 0, size);
        };
        for (auto & it : adapter.ab_map) {
            auto orig = ab_map[it.first];
            auto dev  = it.second;
            set_tensor(orig.a, dev.a);
            set_tensor(orig.b, dev.b);
        }
    }

    // register adapter with model
    model.loras.insert(&adapter);

    LLAMA_LOG_INFO("%s: loaded %zu tensors from lora file\n", __func__, adapter.ab_map.size()*2);
}

llama_adapter_lora * llama_adapter_lora_init(llama_model * model, const char * path_lora) {
    LLAMA_LOG_INFO("%s: loading lora adapter from '%s' ...\n", __func__, path_lora);

    FILE * file = ggml_fopen(path_lora, "rb");
    if (!file) {
        LLAMA_LOG_ERROR("%s: failed to open '%s': %s\n", __func__, path_lora, strerror(errno));
        return nullptr;
    }

    llama_adapter_lora * adapter = llama_adapter_lora_init_from_file_ptr(model, file);
    fclose(file);

    return adapter;
}

llama_adapter_lora * llama_adapter_lora_init_from_file_ptr(llama_model * model, FILE * file) {
    if (!file) {
        LLAMA_LOG_ERROR("%s: file is NULL\n", __func__);
        return nullptr;
    }

    llama_adapter_lora * adapter = new llama_adapter_lora(model);

    try {
        llama_adapter_lora_init_impl(*model, file, *adapter);
        return adapter;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to apply lora adapter: %s\n", __func__, err.what());

        delete adapter;
    }

    return nullptr;
}

int32_t llama_adapter_meta_val_str(const llama_adapter_lora * adapter, const char * key, char * buf, size_t buf_size) {
    const auto & it = adapter->gguf_kv.find(key);
    if (it == adapter->gguf_kv.end()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_adapter_meta_count(const llama_adapter_lora * adapter) {
    return (int)adapter->gguf_kv.size();
}

int32_t llama_adapter_meta_key_by_index(const llama_adapter_lora * adapter, int i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)adapter->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = adapter->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->first.c_str());
}

int32_t llama_adapter_meta_val_str_by_index(const llama_adapter_lora * adapter, int32_t i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)adapter->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = adapter->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

void llama_adapter_lora_free(llama_adapter_lora * adapter) {
    if (adapter == nullptr) {
        return;
    }

    if (adapter->model != nullptr) {
        adapter->model->loras.erase(adapter);
        adapter->model = nullptr;
    }

    delete adapter;
}

uint64_t llama_adapter_get_alora_n_invocation_tokens(const struct llama_adapter_lora * adapter) {
    if (!adapter) {
        return 0;
    }
    return adapter->alora_invocation_tokens.size();
}

const llama_token * llama_adapter_get_alora_invocation_tokens(const llama_adapter_lora * adapter) {
    GGML_ASSERT(adapter);
    return adapter->alora_invocation_tokens.data();
}

//
// particle slider (HyperGAN)
//
// Loads a routed ParticleGAN slider from a GGUF sidecar. Two formats:
//
//   "text-vibe-routed-v2"    (convert_particle_slider_to_gguf.py)
//                            one shared [128, 4] particle bank and four routed
//                            branches (q/k/v/o) on a single transformer layer.
//   "text-vibe-anima-2b-v2"  (convert_particle_slider_anima2b_to_gguf.py)
//                            one shared [256, 4] particle bank and one routed
//                            branch per target projection across all layers
//                            (q/k/v/o on full-attention layers, in_proj_qkv /
//                            out_proj on linear-attention layers), each branch
//                            carrying the anima-2b alpha/rank gain.
//
// The tensors are placed on a device buffer type of the model, so the graph
// ops run on the same device as the projections they modulate.
//

bool llama_particle_slider::load(llama_model & model, const char * path) {
    FILE * file = fopen(path, "rb");
    if (file == nullptr) {
        LLAMA_LOG_ERROR("%s: failed to open particle slider file '%s'\n", __func__, path);
        return false;
    }

    ggml_context * ctx_init = nullptr;
    gguf_init_params meta_gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ &ctx_init,
    };

    gguf_context_ptr ctx_gguf { gguf_init_from_file_ptr(file, meta_gguf_params) };
    if (!ctx_gguf) {
        fclose(file);
        LLAMA_LOG_ERROR("%s: failed to load particle slider from '%s'\n", __func__, path);
        return false;
    }

    ggml_context_ptr ctx_meta { ctx_init };

    // must come after gguf_init_from_file_ptr, the llama_file constructor moves the file position
    llama_file gguf_file(file);

    auto get_kv_str = [&](const std::string & key) -> std::string {
        const int id = gguf_find_key(ctx_gguf.get(), key.c_str());
        return id < 0 ? "" : std::string(gguf_get_val_str(ctx_gguf.get(), id));
    };
    auto get_kv_f32 = [&](const std::string & key) -> float {
        const int id = gguf_find_key(ctx_gguf.get(), key.c_str());
        return id < 0 ? 0.0f : gguf_get_val_f32(ctx_gguf.get(), id);
    };
    auto get_kv_u32 = [&](const std::string & key, uint32_t fallback) -> uint32_t {
        const int id = gguf_find_key(ctx_gguf.get(), key.c_str());
        return id < 0 ? fallback : gguf_get_val_u32(ctx_gguf.get(), id);
    };

    format = get_kv_str("particle_slider.format");
    const bool v1 = format == "text-vibe-routed-v2";
    const bool v2 = format == "text-vibe-anima-2b-v2";
    if (!v1 && !v2) {
        LLAMA_LOG_ERROR("%s: unsupported particle slider format '%s' (expected 'text-vibe-routed-v2' or 'text-vibe-anima-2b-v2')\n", __func__, format.c_str());
        return false;
    }

    default_strength = get_kv_f32("particle_slider.default_strength");

    // HyperGAN alpha calibration (particle_sliders.calibration): the fit's
    // searched serving alpha. When present, strengths are relative to it, so
    // strength 1.0 is the searched best. Without it the sidecar is legacy and
    // strengths stay raw multipliers, exactly as before.
    {
        const int id = gguf_find_key(ctx_gguf.get(), "particle_slider.alpha_searched");
        calibrated = id >= 0;
        alpha_searched = calibrated ? gguf_get_val_f32(ctx_gguf.get(), id) : 1.0f;
        if (calibrated && !(std::isfinite(alpha_searched) && alpha_searched > 0.0f)) {
            LLAMA_LOG_ERROR("%s: particle slider searched alpha %f must be finite and positive\n", __func__, alpha_searched);
            return false;
        }
        if (!calibrated) {
            LLAMA_LOG_WARN("%s: ************************************************************\n", __func__);
            LLAMA_LOG_WARN("%s: UNCALIBRATED PARTICLE SLIDER '%s'\n", __func__, path);
            LLAMA_LOG_WARN("%s: the sidecar has no particle_slider.alpha_searched, so strengths are raw\n", __func__);
            LLAMA_LOG_WARN("%s: doses and 1.0 may be far from the fit's best. Reconvert from a calibrated\n", __func__);
            LLAMA_LOG_WARN("%s: slider.safetensors (python -m particle_sliders.calibration stamp ...).\n", __func__);
            LLAMA_LOG_WARN("%s: ************************************************************\n", __func__);
        }
    }

    // branch plan: the (layer, projection) each sidecar branch binds to, in
    // sidecar branch order. projection kinds: 0=q, 1=k, 2=v, 3=o (full
    // attention), 4=linear in_proj_qkv, 5=linear out_proj.
    struct branch_plan { int32_t layer; int32_t proj; };
    std::vector<branch_plan> plan;

    if (v1) {
        const int id = gguf_find_key(ctx_gguf.get(), "particle_slider.target_layer");
        if (id < 0) {
            LLAMA_LOG_ERROR("%s: particle slider sidecar has no 'particle_slider.target_layer'\n", __func__);
            return false;
        }
        layer = (int32_t) gguf_get_val_u32(ctx_gguf.get(), id);
        if (layer < 0 || layer >= (int32_t) model.hparams.n_layer()) {
            LLAMA_LOG_ERROR("%s: particle slider target layer %d is out of range [0, %u)\n", __func__, layer, model.hparams.n_layer());
            return false;
        }
        for (int32_t p = 0; p < 4; p++) {
            plan.push_back({layer, p});
        }
        branch_scale = 1.0f;
        // the v1 branch order is fixed q/k/v/o — verify the sidecar's
        // recorded targets say the same, so a permuted sidecar cannot
        // misbind silently (older sidecars without the key keep loading)
        {
            const std::string tg = get_kv_str("particle_slider.targets");
            if (!tg.empty()) {
                const std::string want =
                    "layers." + std::to_string(layer) + ".self_attn.q_proj," +
                    "layers." + std::to_string(layer) + ".self_attn.k_proj," +
                    "layers." + std::to_string(layer) + ".self_attn.v_proj," +
                    "layers." + std::to_string(layer) + ".self_attn.o_proj";
                if (tg != want) {
                    LLAMA_LOG_ERROR("%s: v1 particle slider targets '%s' do not match the expected q/k/v/o order for layer %d\n", __func__, tg.c_str(), layer);
                    return false;
                }
            }
        }
    } else {
        layer = -1;
        const uint32_t rank  = get_kv_u32("particle_slider.rank", 16);
        const float    alpha = get_kv_f32("particle_slider.alpha");
        if (rank == 0 || alpha == 0.0f) {
            LLAMA_LOG_ERROR("%s: anima-2b sidecar lacks a valid 'particle_slider.rank'/'particle_slider.alpha'\n", __func__);
            return false;
        }
        branch_scale = alpha / (float) rank;

        const int id = gguf_find_key(ctx_gguf.get(), "particle_slider.targets");
        if (id < 0 || gguf_get_kv_type(ctx_gguf.get(), id) != GGUF_TYPE_ARRAY ||
            gguf_get_arr_type(ctx_gguf.get(), id) != GGUF_TYPE_STRING) {
            LLAMA_LOG_ERROR("%s: anima-2b sidecar has no 'particle_slider.targets' string array\n", __func__);
            return false;
        }
        const size_t n_targets = gguf_get_arr_n(ctx_gguf.get(), id);
        const uint32_t branch_count = get_kv_u32("particle_slider.branch_count", (uint32_t) n_targets);
        if (branch_count != n_targets || n_targets == 0) {
            LLAMA_LOG_ERROR("%s: anima-2b sidecar branch_count %u does not match %zu targets\n", __func__, branch_count, n_targets);
            return false;
        }
        for (size_t i = 0; i < n_targets; i++) {
            const std::string t = gguf_get_arr_str(ctx_gguf.get(), id, i);
            int32_t bl = -1, bp = -1;
            bool ok_parse = false;
            if (t.rfind("layers.", 0) == 0) {
                const size_t dot = t.find('.', 7);
                if (dot != std::string::npos) {
                    try {
                        const std::string seg = t.substr(7, dot - 7);
                        size_t used = 0;
                        bl = (int32_t) std::stoi(seg, &used);
                        if (used != seg.size()) {
                            bl = -1;
                        }
                    } catch (...) {
                        bl = -1;
                    }
                    const std::string rest = t.substr(dot + 1);
                    if      (rest == "self_attn.q_proj")        { bp = 0; ok_parse = true; }
                    else if (rest == "self_attn.k_proj")        { bp = 1; ok_parse = true; }
                    else if (rest == "self_attn.v_proj")        { bp = 2; ok_parse = true; }
                    else if (rest == "self_attn.o_proj")        { bp = 3; ok_parse = true; }
                    else if (rest == "linear_attn.in_proj_qkv") { bp = 4; ok_parse = true; }
                    else if (rest == "linear_attn.out_proj")    { bp = 5; ok_parse = true; }
                }
            }
            if (!ok_parse || bl < 0 || bl >= (int32_t) model.hparams.n_layer()) {
                LLAMA_LOG_ERROR("%s: anima-2b sidecar target '%s' is not a known Qwen4 projection\n", __func__, t.c_str());
                return false;
            }
            plan.push_back({bl, bp});
        }
    }

    // tensors of the sidecar (metadata only at this point)
    std::map<std::string, ggml_tensor *> tensors;
    for (ggml_tensor * cur = ggml_get_first_tensor(ctx_meta.get()); cur; cur = ggml_get_next_tensor(ctx_meta.get(), cur)) {
        if (!tensors.emplace(cur->name, cur).second) {
            LLAMA_LOG_ERROR("%s: particle slider sidecar has a duplicate tensor named '%s'\n", __func__, cur->name);
            return false;
        }
    }
    auto find_tensor = [&](const std::string & name) -> ggml_tensor * {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : it->second;
    };

    // device context on a model buffer type (single-device serving: every
    // layer's projections live on the same backend as layer 0's here)
    const ggml_backend_buffer_type_t buft = model.select_buft(v1 ? layer : 0);

    ggml_context * ctx_dev = nullptr;
    {
        ggml_init_params params = {
            /*.mem_size   =*/ (gguf_get_n_tensors(ctx_gguf.get()) + 1)*ggml_tensor_overhead(),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        ctx_dev = ggml_init(params);
    }
    if (!ctx_dev) {
        LLAMA_LOG_ERROR("%s: failed to allocate context for particle slider\n", __func__);
        return false;
    }
    ctx.reset(ctx_dev);

    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> dev_tensors; // (meta, device)
    auto dup_tensor = [&](const std::string & name) -> ggml_tensor * {
        ggml_tensor * orig = find_tensor(name);
        if (!orig) {
            LLAMA_LOG_ERROR("%s: particle slider tensor '%s' is missing\n", __func__, name.c_str());
            return nullptr;
        }
        ggml_tensor * dev = ggml_dup_tensor(ctx_dev, orig);
        ggml_set_name(dev, orig->name);
        dev_tensors.emplace_back(orig, dev);
        return dev;
    };

    bool ok = true;

    particles = dup_tensor("particles");
    ok &= particles != nullptr;

    branches.clear();
    branch_map.clear();
    for (size_t b = 0; b < plan.size() && ok; b++) {
        llama_particle_slider_branch br;
        br.layer = plan[b].layer;
        br.proj  = plan[b].proj;
        const std::string prefix = "branches." + std::to_string(b);
        br.down_w = dup_tensor(prefix + ".down.weight");
        br.up_w   = dup_tensor(prefix + ".up.weight");
        for (int j = 0; j < 4; j++) {
            const std::string idx = std::to_string(2*j);
            br.router_w[j] = dup_tensor(prefix + ".routed.router." + idx + ".weight");
            br.router_b[j] = dup_tensor(prefix + ".routed.router." + idx + ".bias");
            br.net_w[j]    = dup_tensor(prefix + ".routed.net."    + idx + ".weight");
            br.net_b[j]    = dup_tensor(prefix + ".routed.net."    + idx + ".bias");
        }
        ok &= br.down_w && br.up_w;
        for (int j = 0; j < 4; j++) {
            ok &= br.router_w[j] && br.router_b[j] && br.net_w[j] && br.net_b[j];
        }
        if (!ok) {
            return false;
        }
        const auto key = std::make_pair(br.layer, br.proj);
        if (branch_map.count(key)) {
            LLAMA_LOG_ERROR("%s: particle slider binds layer %d projection %d twice\n", __func__, br.layer, br.proj);
            return false;
        }
        branch_map[key] = branches.size();
        branches.push_back(br);
    }
    if (!ok) {
        return false;
    }

    // bank geometry, from the tensor itself: ggml layout [particle_dim, n_particles]
    particle_dim = particles->ne[0];
    n_particles  = particles->ne[1];
    if (particles->type != GGML_TYPE_F32 || particle_dim <= 0 || n_particles <= 0) {
        LLAMA_LOG_ERROR("%s: particle slider 'particles' has unexpected type/shape\n", __func__);
        return false;
    }
    if (v2 && get_kv_u32("particle_slider.particle_dim", (uint32_t) particle_dim) != (uint32_t) particle_dim) {
        LLAMA_LOG_ERROR("%s: anima-2b sidecar particle_dim metadata disagrees with the bank tensor\n", __func__);
        return false;
    }

    // the z mix needs the bank in the opposite orientation; keep a transposed copy
    particles_t = ggml_new_tensor_2d(ctx_dev, GGML_TYPE_F32, n_particles, particle_dim);
    ggml_set_name(particles_t, "particles_t");

    // shape validation: the MLP shapes must be self-consistent with the bank
    // and the branch rank (this covers both formats' geometries)
    for (size_t b = 0; b < branches.size(); b++) {
        const llama_particle_slider_branch & br = branches[b];
        const int64_t rank_r = br.down_w->ne[1];
        const int64_t rw     = br.router_w[0]->ne[1];
        const int64_t bw     = br.net_w[0]->ne[1];
        ok &= br.down_w->type == GGML_TYPE_F32 && br.up_w->type == GGML_TYPE_F32;
        ok &= br.up_w->ne[0] == rank_r;
        ok &= br.router_w[0]->ne[0] == rank_r && br.router_w[0]->ne[1] == rw;
        ok &= br.router_w[1]->ne[0] == rw && br.router_w[1]->ne[1] == rw;
        ok &= br.router_w[2]->ne[0] == rw && br.router_w[2]->ne[1] == rw;
        ok &= br.router_w[3]->ne[0] == rw && br.router_w[3]->ne[1] == particle_dim;
        ok &= br.net_w[0]->ne[0] == rank_r + particle_dim && br.net_w[0]->ne[1] == bw;
        ok &= br.net_w[1]->ne[0] == bw && br.net_w[1]->ne[1] == bw;
        ok &= br.net_w[2]->ne[0] == bw && br.net_w[2]->ne[1] == bw;
        ok &= br.net_w[3]->ne[0] == bw && br.net_w[3]->ne[1] == rank_r;
        for (int j = 0; j < 4; j++) {
            ok &= br.router_w[j]->type == GGML_TYPE_F32 && br.net_w[j]->type == GGML_TYPE_F32;
            ok &= br.router_b[j]->type == GGML_TYPE_F32 && br.net_b[j]->type == GGML_TYPE_F32;
        }
        ok &= br.router_b[0]->ne[0] == rw && br.router_b[1]->ne[0] == rw &&
              br.router_b[2]->ne[0] == rw && br.router_b[3]->ne[0] == particle_dim;
        ok &= br.net_b[0]->ne[0] == bw && br.net_b[1]->ne[0] == bw &&
              br.net_b[2]->ne[0] == bw && br.net_b[3]->ne[0] == rank_r;
        if (v2) {
            ok &= rank_r == (int64_t) get_kv_u32("particle_slider.rank", 16);
        }
        if (!ok) {
            LLAMA_LOG_ERROR("%s: particle slider branch %zu has unexpected tensor shapes\n", __func__, b);
            return false;
        }
    }

    // the branches must line up with the bound projections of this model
    for (size_t b = 0; b < branches.size(); b++) {
        const llama_particle_slider_branch & br = branches[b];
        const llama_layer & ml = model.layers[br.layer];
        const ggml_tensor * host = nullptr;
        int64_t host_out = -1;
        switch (br.proj) {
            case 0: host = ml.wq; break;
            case 1: host = ml.wk; break;
            case 2: host = ml.wv; break;
            case 3: host = ml.wo; break;
            case 4: {
                host = ml.wqkv_z ? ml.wqkv_z : ml.wqkv;
                if (host) {
                    host_out = ml.wqkv_z
                        ? host->ne[1] - model.hparams.ssm_d_state * model.hparams.ssm_dt_rank
                        : host->ne[1];
                }
                break;
            }
            case 5: host = ml.ssm_out; break;
            default: break;
        }
        if (!host) {
            LLAMA_LOG_ERROR("%s: particle slider branch %zu binds layer %d projection %d, which this model does not have\n",
                    __func__, b, br.layer, br.proj);
            return false;
        }
        if (host_out < 0) {
            host_out = host->ne[1];
        }
        if (br.down_w->ne[0] != host->ne[0] || br.up_w->ne[1] != host_out) {
            LLAMA_LOG_ERROR("%s: particle slider branch %zu does not match layer %d projection '%s' shape\n",
                    __func__, b, br.layer, host->name);
            return false;
        }
    }

    // allocate the device buffer
    buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_dev, buft));
    if (!buf) {
        LLAMA_LOG_ERROR("%s: failed to allocate buffer for particle slider\n", __func__);
        return false;
    }

    // copy the tensor data from the file
    auto read_tensor_data = [&](ggml_tensor * orig, std::vector<uint8_t> & out) -> bool {
        const size_t offs = gguf_get_data_offset(ctx_gguf.get()) + gguf_get_tensor_offset(ctx_gguf.get(), gguf_find_tensor(ctx_gguf.get(), orig->name));
        const size_t size = ggml_nbytes(orig);
        if (offs + size < offs || offs + size > gguf_file.size()) {
            LLAMA_LOG_ERROR("%s: particle slider tensor '%s' data is not within the file bounds\n", __func__, orig->name);
            return false;
        }
        out.resize(size);
        gguf_file.seek(offs, SEEK_SET);
        gguf_file.read_raw(out.data(), size);
        return true;
    };

    std::vector<uint8_t> read_buf;
    for (auto & it : dev_tensors) {
        if (!read_tensor_data(it.first, read_buf)) {
            return false;
        }
        ggml_backend_tensor_set(it.second, read_buf.data(), 0, read_buf.size());
    }

    // fill the transposed bank: particles_t(p, d) = particles(d, p)
    {
        ggml_tensor * orig = find_tensor("particles");
        if (!read_tensor_data(orig, read_buf)) {
            return false;
        }
        const float * src = (const float *) read_buf.data();
        std::vector<float> transposed((size_t) (n_particles * particle_dim));
        for (int64_t d = 0; d < particle_dim; d++) {
            for (int64_t p = 0; p < n_particles; p++) {
                transposed[p + n_particles*d] = src[d + particle_dim*p];
            }
        }
        ggml_backend_tensor_set(particles_t, transposed.data(), 0, transposed.size()*sizeof(float));
    }

    loaded = true;

    LLAMA_LOG_INFO("%s: loaded particle slider from '%s': format %s, %zu branches, %s %.5f, %.2f MiB on %s\n",
            __func__, path, format.c_str(), branches.size(),
            calibrated ? "searched alpha (strength 1.0)" : "uncalibrated native strength",
            calibrated ? alpha_searched : default_strength,
            ggml_backend_buffer_get_size(buf.get())/1024.0/1024.0, ggml_backend_buffer_name(buf.get()));

    return true;
}


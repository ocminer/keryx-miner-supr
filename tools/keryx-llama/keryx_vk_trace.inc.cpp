// H15 trace bridge for the existing Vulkan model owner. The native Vulkan kernels
// are attributed in vulkan-patches/0001-h15-vulkan-trace.patch. Batch declarations
// follow the node's expected_ubatch rule, independently of Vulkan's physical batch.
// Included after KeryxLlama and the ordinary engine implementation.

struct KeryxVkTrace {
    uint32_t max_ctx = 0;
    // Tokens fed per traced step: 8, or 64 for a model with routed experts and without recurrent
    // layers on a card of 20 GB or more (set when the trace is configured). A product costs little more for 64 tokens than for 8 (per-node work
    // dominates), so wide steps read a prompt about three times faster. Models with recurrent
    // layers keep steps of 8: their per-token state updates gain little, and their record slots
    // hold 8 tokens (VK_KERYX_REC_TOKENS).
    uint32_t physical_batch = 8;
    // Recurrent layers checkpoint their state every `rec_interval` positions (0: none): a step
    // may end a checkpoint interval but not cross one.
    uint32_t rec_interval = 0;
    uint32_t room(uint32_t pos, uint32_t boundary) const {
        const uint32_t r = boundary - pos;
        return rec_interval ? std::min(r, rec_interval - pos % rec_interval) : r;
    }
    bool configured = false;
    bool sequence = false;
    int (*after_batch)(void*, uint32_t) = nullptr;
    void* callback_data = nullptr;
    // The host reads the cache rows in slices while the evaluation runs (sequence leaves of a
    // model with sliding-window layers): those layers keep only their window.
    bool windowed = false;
    // H18 decision model with a pointer head (`<arch>.decision.type` = kev): every position is an
    // output row, and the head rows of the marker positions and of the last prompt position are kept.
    bool decision = false;
    llama_token decision_marker = -1;
    bool decision_ok = false;
    std::vector<uint32_t> decision_pos;
    std::vector<float> decision_rows;
};

static thread_local std::string keryx_vk_trace_error;

static int keryx_vk_fail(KeryxLlama* h, const char* detail, int rc = -5) {
    keryx_vk_trace_error = detail;
    if (h) {
        const char* native = ggml_backend_vk_keryx_trace_error(h->gpu);
        if (native && *native) keryx_vk_trace_error += std::string(": ") + native;
    }
    return rc;
}

static void keryx_vk_trace_free(KeryxLlama* h) {
    if (!h || !h->trace) return;
    ggml_backend_vk_keryx_trace_release(h->gpu);
    delete h->trace;
    h->trace = nullptr;
}

// Whether the model routes tokens to experts (`<architecture>.expert_count` > 0).
static bool keryx_vk_has_experts(const llama_model* model, const char* arch) {
    char v[32] = {};
    const std::string key = std::string(arch) + ".expert_count";
    return llama_model_meta_val_str(model, key.c_str(), v, sizeof(v)) > 0 && strtol(v, nullptr, 10) > 0;
}

static int keryx_vk_trace_context(KeryxLlama* h) {
    if (!h || !h->trace || !h->trace->configured) return -5;
    keryx_llama_pom_release_pad(h);
    if (h->ctx) { llama_free(h->ctx); h->ctx = nullptr; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = h->trace->max_ctx;
    cp.n_batch = cp.n_ubatch = std::max(8u, h->trace->physical_batch);
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.type_k = cp.type_v = GGML_TYPE_Q8_0;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    // The proof may open an earlier position of a sliding-window layer after
    // generation. Keep its cache rows instead of recycling their storage.
    cp.swa_full = !h->trace->windowed;
    if (h->trace->decision) {
        cp.embeddings = true;
        cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    }
    h->trace->decision_ok = false;
    h->trace->decision_pos.clear();
    h->trace->decision_rows.clear();
    h->ctx = llama_init_from_model(h->model, cp);
    if (!h->ctx) return keryx_vk_fail(h, "Vulkan traced context allocation failed", -2);
    llama_sampler_reset(h->smpl);
    return 0;
}

// Tokens of the traced step that starts at `pos` and may run to `boundary`: the widest of the
// step sizes that fits. The layout is a function of the position and the prompt length alone, so
// a replay feeds exactly the steps of the first evaluation (kernels differ with the width of a
// step in their last bits, and a replay has to reproduce the committed leaves exactly). Few
// sizes, because every width of a product kernel is a pipeline of its own.
static uint32_t keryx_vk_step(uint32_t physical, uint32_t room) {
    if (physical <= 8) return std::min(physical, room);
    for (uint32_t n : {64u, 16u, 8u})
        if (n <= physical && n <= room) return n;
    return room;
}

static int keryx_vk_trace_feed(KeryxLlama* h, const int32_t* tokens, uint32_t start,
                              uint32_t count, uint32_t n_prompt) {
    uint32_t consumed = 0;
    while (consumed < count) {
        const uint32_t pos = start + consumed;
        const uint32_t declared = pos < n_prompt ? std::min(512u, n_prompt - pos / 512u * 512u) : 1u;
        const uint32_t boundary = pos < n_prompt ? std::min(n_prompt, (pos / 512u + 1) * 512u) : pos + 1;
        const uint32_t n = std::min(keryx_vk_step(h->trace->physical_batch, h->trace->room(pos, boundary)), count - consumed);
        if (!n || ggml_backend_vk_keryx_trace_ubatch_as(h->gpu, pos, n, declared) != 0)
            return keryx_vk_fail(h, "Vulkan trace batch refused");
        llama_batch batch = llama_batch_init(n, 0, 1);
        batch.n_tokens = n;
        for (uint32_t j = 0; j < n; ++j) {
            batch.token[j] = tokens[consumed + j];
            batch.pos[j] = pos + j;
            batch.n_seq_id[j] = 1;
            batch.seq_id[j][0] = 0;
            batch.logits[j] = h->trace->decision || j + 1 == n;
        }
        const int rc = llama_decode(h->ctx, batch);
        // Decode can leave backend transfers and host copies pending. Complete
        // them before releasing the batch or advancing the trace's positions;
        // waiting on the Vulkan queue alone does not submit pending work.
        llama_synchronize(h->ctx);
        llama_batch_free(batch);
        if (rc != 0) return keryx_vk_fail(h, "Vulkan traced decode failed", -3);
        const char* trace_error = ggml_backend_vk_keryx_trace_error(h->gpu);
        if (trace_error && *trace_error) return keryx_vk_fail(h, "Vulkan traced node failed");
        if (h->trace->after_batch && h->trace->after_batch(h->trace->callback_data, n) != 0)
            return keryx_vk_fail(h, "Vulkan sequence capture failed");
        if (h->trace->decision && h->trace->decision_ok && pos < n_prompt) {
            // The head rows of the marker positions and of the last prompt position (the CUDA
            // engine's keryx_keep_decision_rows).
            const int width = llama_model_n_embd_out(h->model);
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t p = pos + j;
                if (tokens[consumed + j] != h->trace->decision_marker && p + 1 != n_prompt) continue;
                const float* row = llama_get_embeddings_ith(h->ctx, (int32_t)j);
                if (!row || width <= 0) { h->trace->decision_ok = false; break; }
                h->trace->decision_pos.push_back(p);
                h->trace->decision_rows.insert(h->trace->decision_rows.end(), row, row + width);
            }
        }
        consumed += n;
    }
    return 0;
}

static int keryx_vk_replay_to(KeryxLlama* h, const int32_t* tokens, uint32_t n_tokens,
                             uint32_t n_prompt, uint32_t last) {
    if (!n_prompt || n_prompt > n_tokens || last >= n_tokens) return -1;
    // The prompt is fed in the steps of the first evaluation, up to the end of the one holding `last`.
    uint32_t prompt_end = n_prompt;
    for (uint32_t pos = 0; last < n_prompt && pos < n_prompt;) {
        const uint32_t boundary = std::min(n_prompt, (pos / 512u + 1) * 512u);
        pos += keryx_vk_step(h->trace->physical_batch, h->trace->room(pos, boundary));
        if (pos > last) { prompt_end = pos; break; }
    }
    int rc = keryx_vk_trace_feed(h, tokens, 0, prompt_end, n_prompt);
    if (rc != 0) return rc;
    for (uint32_t p = n_prompt; p <= last; ++p) {
        rc = keryx_vk_trace_feed(h, tokens + p, p, 1, n_prompt);
        if (rc != 0) return rc;
    }
    return 0;
}

// Whether the model answers decisions by a pointer head (`<arch>.decision.type` = kev). Other
// decision types read output-head logits and run as a plain model.
static bool keryx_vk_is_decision_model(const llama_model* model) {
    char arch[64] = {0};
    char v[64] = {0};
    if (llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) < 0) return false;
    if (llama_model_meta_val_str(model, (std::string(arch) + ".decision.type").c_str(), v, sizeof(v)) < 0) return false;
    return std::string(v) == "kev";
}

static llama_token keryx_vk_trace_pad(const llama_vocab* vocab) {
    llama_token pad = llama_vocab_eot(vocab);
    if (pad == LLAMA_TOKEN_NULL) pad = llama_vocab_eos(vocab);
    return pad == LLAMA_TOKEN_NULL ? 0 : pad;
}

extern "C" {

// 2 = H18: keryx_llama_tokenize, keryx_llama_trace_tokens, keryx_llama_decision_rows and
// keryx_llama_last_logits; decision models with a pointer head trace every position as an output.
// 3 = keryx_llama_vk_sequence_windowed and keryx_llama_vk_sequence_state_range (cache rows read in
// slices, sliding-window layers keep only their window).
int keryx_llama_vk_trace_abi() { return 4; }
const char* keryx_llama_last_error() { return keryx_vk_trace_error.c_str(); }

// Identity comes from the physical device owning the model, not an OpenCL or
// ggml ordinal in a different enumeration. Driver identity also binds replay.
int keryx_llama_vk_trace_identity(KeryxLlama* h, char* name, size_t name_cap,
                                 char* driver, size_t driver_cap) try {
    if (!h || !h->phys || !name || name_cap < 2 || !driver || driver_cap < 2) return -1;
    VkPhysicalDeviceDriverProperties dp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props.pNext = &dp;
    vkGetPhysicalDeviceProperties2(h->phys, &props);
    const auto& p = props.properties;
    const std::string gpu = std::string(p.deviceName) + ":" + std::to_string(p.vendorID) + ":" + std::to_string(p.deviceID);
    std::string version = std::to_string(dp.driverID) + ":" + std::to_string(p.driverVersion) + ":" + dp.driverName + ":" + dp.driverInfo + ":";
    const char* hex = "0123456789abcdef";
    for (uint8_t b : p.pipelineCacheUUID) { version += hex[b >> 4]; version += hex[b & 15]; }
    if (gpu.size() >= name_cap || version.size() >= driver_cap) return -1;
    memcpy(name, gpu.c_str(), gpu.size() + 1);
    memcpy(driver, version.c_str(), version.size() + 1);
    return 0;
} catch (const std::exception& e) {
    keryx_vk_trace_error = std::string("Vulkan trace operation failed: ") + e.what();
    return -5;
} catch (...) {
    keryx_vk_trace_error = "Vulkan trace operation failed with an unknown native exception";
    return -5;
}

int keryx_llama_trace_configure(KeryxLlama* h, const void* manifest, size_t manifest_len, int max_pos) try {
    if (!h || !h->model || !h->loaded_context || !manifest || !manifest_len || max_pos < 0) return -1;
    std::lock_guard<std::mutex> guard(h->gen_lock);
    if (!h->trace) {
        h->trace = new KeryxVkTrace();
        h->trace->max_ctx = h->loaded_context;
        // Head-slice MLA products run one token at a time. Their declared
        // prompt batch/layout remains the consensus 512-token rule.
        char arch[64] = {};
        if (llama_model_meta_val_str(h->model, "general.architecture", arch, sizeof(arch)) > 0 && strcmp(arch, "kimi-linear") == 0)
            h->trace->physical_batch = 1;
        else if (!llama_model_is_recurrent(h->model) && !llama_model_is_hybrid(h->model) && !keryx_vk_is_decision_model(h->model) &&
                 keryx_vk_has_experts(h->model, arch)) {
            // Measured: a model with routed experts (Gemma-4-26B-A4B) reads a prompt three times
            // faster in steps of 64; dense models (Gemma-4-12B) do not gain and keep steps of 8.
            // Only on a card of 20 GB or more: on a 16 GB card that a model nearly fills, the
            // wider context was sometimes pushed out of video memory and ran thirty times slower.
            // The card's size, not its free memory: a replay after a restart must pick the same width.
            size_t vram_free = 0, vram_total = 0;
            ggml_backend_vk_get_device_memory(h->gpu, &vram_free, &vram_total);
            if (vram_total >= (size_t)19 << 30) h->trace->physical_batch = 64;
        }
        if (const char* wide = getenv("KERYX_VK_TRACE_BATCH")) {
            // Diagnostics: tokens fed per traced step (the declared batch is unaffected). Answers
            // can only be replayed with the step width they were given with.
            const long n = strtol(wide, nullptr, 10);
            if (n >= 1 && n <= 64) h->trace->physical_batch = (uint32_t)n;
        }
        if (keryx_vk_is_decision_model(h->model)) {
            llama_token t[4];
            const int k = llama_tokenize(llama_model_get_vocab(h->model), "<|box_end|>", 11, t, 4, false, true);
            h->trace->decision_marker = k == 1 ? t[0] : -1;
            h->trace->decision = k == 1;
        }
    }
    const uint32_t capacity = max_pos ? (uint32_t)max_pos : h->trace->max_ctx;
    const int rc = ggml_backend_vk_keryx_trace_configure(h->gpu, manifest, manifest_len, capacity);
    h->trace->configured = rc == 0;
    h->trace->sequence = false;
    return rc ? keryx_vk_fail(h, "Vulkan trace configuration failed") : 0;
} catch (const std::exception& e) {
    keryx_vk_trace_error = std::string("Vulkan trace operation failed: ") + e.what();
    return -5;
} catch (...) {
    keryx_vk_trace_error = "Vulkan trace operation failed with an unknown native exception";
    return -5;
}

int keryx_llama_trace_leaf_count(KeryxLlama* h) try {
    return h && h->trace && h->trace->configured ? ggml_backend_vk_keryx_trace_leaf_count(h->gpu) : -1;
} catch (const std::exception& e) {
    keryx_vk_trace_error = std::string("Vulkan trace operation failed: ") + e.what();
    return -5;
} catch (...) {
    keryx_vk_trace_error = "Vulkan trace operation failed with an unknown native exception";
    return -5;
}

int keryx_llama_trace_read(KeryxLlama* h, uint8_t* leaves, size_t leaves_cap,
                          uint32_t* ubatch, size_t ubatch_cap, uint32_t* n_pos) try {
    if (!h || !h->trace || !h->trace->configured) return -1;
    return ggml_backend_vk_keryx_trace_read(h->gpu, leaves, leaves_cap, ubatch, ubatch_cap, n_pos);
} catch (const std::exception& e) {
    keryx_vk_trace_error = std::string("Vulkan trace operation failed: ") + e.what();
    return -5;
} catch (...) {
    keryx_vk_trace_error = "Vulkan trace operation failed with an unknown native exception";
    return -5;
}

int keryx_llama_vk_sequence_configure(KeryxLlama* h, uint32_t layers, uint32_t heads,
                                     const uint32_t* recurrent, uint32_t n_recur, uint32_t interval) try {
    if (!h || !h->trace || !h->trace->configured || (n_recur && !recurrent)) return -1;
    int rc = ggml_backend_vk_keryx_lse_configure(h->gpu, layers, heads);
    if (!rc) rc = ggml_backend_vk_keryx_recur_configure(h->gpu, recurrent, n_recur, interval);
    h->trace->sequence = !rc && (layers || n_recur);
    h->trace->rec_interval = (!rc && n_recur) ? interval : 0;
    return rc ? keryx_vk_fail(h, "Vulkan sequence configuration failed") : 0;
} catch (const std::exception& e) {
    keryx_vk_trace_error = std::string("Vulkan trace operation failed: ") + e.what();
    return -5;
} catch (...) {
    keryx_vk_trace_error = "Vulkan trace operation failed with an unknown native exception";
    return -5;
}

int keryx_llama_vk_batch_callback(KeryxLlama* h, int (*callback)(void*, uint32_t), void* data) try {
    if (!h || !h->trace) return -1;
    h->trace->after_batch = callback;
    h->trace->callback_data = data;
    return 0;
} catch (const std::exception& e) {
    keryx_vk_trace_error = std::string("Vulkan trace operation failed: ") + e.what();
    return -5;
} catch (...) {
    keryx_vk_trace_error = "Vulkan trace operation failed with an unknown native exception";
    return -5;
}

int keryx_llama_vk_recurrent_read(KeryxLlama* h, uint8_t* records, size_t records_cap,
                                 uint8_t* checkpoints, size_t checkpoints_cap,
                                 uint32_t* n_tokens, uint32_t* has_checkpoint) try {
    if (!h || !h->trace) return -1;
    return ggml_backend_vk_keryx_recur_read(h->gpu, records, records_cap, checkpoints,
                                         checkpoints_cap, n_tokens, has_checkpoint);
} catch (const std::exception& e) {
    keryx_vk_trace_error = std::string("Vulkan trace operation failed: ") + e.what();
    return -5;
} catch (...) {
    keryx_vk_trace_error = "Vulkan trace operation failed with an unknown native exception";
    return -5;
}

size_t keryx_llama_vk_sequence_state(KeryxLlama* h, uint8_t* out, size_t cap) try {
    if (!h || !h->ctx || !h->trace) return 0;
    const size_t need = llama_state_seq_get_size_ext(h->ctx, 0, 1u << 31);
    if (!out) return need;
    if (cap < need) return 0;
    return llama_state_seq_get_data_ext(h->ctx, out, cap, 0, 1u << 31);
} catch (const std::exception& e) {
    keryx_vk_trace_error = std::string("Vulkan trace operation failed: ") + e.what();
    return 0;
} catch (...) {
    keryx_vk_trace_error = "Vulkan trace operation failed with an unknown native exception";
    return 0;
}

// Sliding-window layers keep only their window when `on`; the host must then read the cache rows
// of every position with keryx_llama_vk_sequence_state_range before the window passes them
// (at least every 128 positions). 0 ok, -1 arguments, -2 the model's window is too small.
int keryx_llama_vk_sequence_windowed(KeryxLlama* h, int on) try {
    if (!h || !h->model || !h->trace) return -1;
    if (on && h->model->hparams.n_swa < 512) {
        h->trace->windowed = false;
        return -2;
    }
    h->trace->windowed = on != 0;
    return 0;
} catch (...) {
    keryx_vk_trace_error = "Vulkan trace operation failed with an unknown native exception";
    return -5;
}

// The sequence state of the cells holding positions [p0, p1) (same layout as
// keryx_llama_vk_sequence_state). Returns the size (with `out` null: the size needed), 0 on error.
size_t keryx_llama_vk_sequence_state_range(KeryxLlama* h, uint32_t p0, uint32_t p1, uint8_t* out, size_t cap) try {
    if (!h || !h->ctx || !h->trace || p1 <= p0) return 0;
    llama_keryx_state_range((llama_pos)p0, (llama_pos)p1);
    size_t n = 0;
    try {
        const size_t need = llama_state_seq_get_size_ext(h->ctx, 0, 1u << 31);
        if (!out) n = need;
        else if (cap >= need) n = llama_state_seq_get_data_ext(h->ctx, out, cap, 0, 1u << 31);
    } catch (...) {
        llama_keryx_state_range(-1, -1);
        throw;
    }
    llama_keryx_state_range(-1, -1);
    return n;
} catch (const std::exception& e) {
    keryx_vk_trace_error = std::string("Vulkan trace operation failed: ") + e.what();
    return 0;
} catch (...) {
    keryx_vk_trace_error = "Vulkan trace operation failed with an unknown native exception";
    return 0;
}

int keryx_llama_vk_lse_read(KeryxLlama* h, float* out, size_t cap, uint32_t n_pos) try {
    return h && h->trace ? ggml_backend_vk_keryx_lse_read(h->gpu, out, cap, n_pos) : -1;
} catch (const std::exception& e) {
    keryx_vk_trace_error = std::string("Vulkan trace operation failed: ") + e.what();
    return -5;
} catch (...) {
    keryx_vk_trace_error = "Vulkan trace operation failed with an unknown native exception";
    return -5;
}

// 0.16.2: explicit byte lengths, so `prompt`/`rest` may contain NUL bytes (the node accepts such
// prompts; the FULL bytes are tokenized). keryx_llama_generate_traced below is the strlen() wrapper.
int keryx_llama_generate_traced_n(KeryxLlama* h, const char* prompt, size_t prompt_len, const int32_t* prefix,
                                  int n_prefix, int head_tokens, const char* rest, size_t rest_len, int max_tokens,
                                  char* out, int cap, int32_t* tokens, int tokens_cap, int* n_prompt_out,
                                  int* n_fed_out, int min_prompt, int answer_bytes_per_position) try {
    if (!h || !h->trace || !h->trace->configured || !prompt || !out || cap < 2 || !tokens ||
        tokens_cap < 1 || !n_prompt_out || !n_fed_out || max_tokens < 0 || max_tokens > 2048 ||
        n_prefix < 0 || min_prompt < 0 || answer_bytes_per_position < 0 ||
        (n_prefix && (!prefix || (!rest && rest_len > 0)))) return -1;
    if (prompt_len > (size_t(1) << 30) || rest_len > (size_t(1) << 30)) return -1;
    if (!n_prefix) rest_len = 0;
    std::lock_guard<std::mutex> guard(h->gen_lock);
    const llama_vocab* vocab = llama_model_get_vocab(h->model);
    if ((uint32_t)min_prompt > h->trace->max_ctx || (uint32_t)n_prefix > h->trace->max_ctx)
        return keryx_vk_fail(nullptr, "Prefix or padding exceeds the traced context", -2);
    std::vector<llama_token> prompt_tokens(prompt_len + 16);
    int n = llama_tokenize(vocab, prompt, (int32_t)prompt_len, prompt_tokens.data(), (int32_t)prompt_tokens.size(), true, true);
    if (n <= 0) return -1;
    prompt_tokens.resize(n);
    if (n_prefix) {
        if (n != head_tokens) return keryx_vk_fail(nullptr, "Request prefix head token count differs", -8);
        const int n_vocab = llama_vocab_n_tokens(vocab);
        for (int i = 0; i < n_prefix; ++i) {
            if (prefix[i] < 0 || prefix[i] >= n_vocab) return -1;
            prompt_tokens.push_back(prefix[i]);
        }
        if (rest_len) {
            std::vector<llama_token> tail(rest_len + 16);
            const int nr = llama_tokenize(vocab, rest, (int32_t)rest_len, tail.data(), (int32_t)tail.size(), false, true);
            if (nr < 0) return -1;
            prompt_tokens.insert(prompt_tokens.end(), tail.begin(), tail.begin() + nr);
        }
    }
    const llama_token pad = keryx_vk_trace_pad(vocab);
    if ((size_t)min_prompt > prompt_tokens.size()) prompt_tokens.resize(min_prompt, pad);
    n = (int)prompt_tokens.size();
    if ((uint64_t)n + 16 > h->trace->max_ctx) return keryx_vk_fail(nullptr, "Prompt exceeds the Vulkan traced context", -2);
    if (n > tokens_cap) return -1;
    int rc = keryx_vk_trace_context(h);
    if (rc) return rc;
    if (ggml_backend_vk_keryx_trace_begin(h->gpu)) return keryx_vk_fail(h, "Cannot begin Vulkan trace");
    memcpy(tokens, prompt_tokens.data(), n * sizeof(int32_t));
    int fed = n, written = 0;
    rc = keryx_vk_trace_feed(h, tokens, 0, n, n);
    const int budget = std::min({max_tokens, tokens_cap - n, (int)h->trace->max_ctx - n - 1});
    for (int i = 0; !rc && i < budget; ++i) {
        const llama_token token = llama_sampler_sample(h->smpl, h->ctx, -1);
        if (llama_vocab_is_eog(vocab, token)) break;
        std::vector<char> piece(256);
        int bytes = llama_token_to_piece(vocab, token, piece.data(), (int)piece.size(), 0, true);
        if (bytes < 0) {
            piece.resize((size_t)-bytes);
            bytes = llama_token_to_piece(vocab, token, piece.data(), (int)piece.size(), 0, true);
        }
        if (bytes < 0) { rc = -3; break; }
        if (bytes >= cap - written) break;
        memcpy(out + written, piece.data(), bytes);
        written += bytes;
        tokens[fed] = token;
        rc = keryx_vk_trace_feed(h, tokens + fed, fed, 1, n);
        ++fed;
    }
    if (!rc && answer_bytes_per_position) {
        const int need = std::min(written / answer_bytes_per_position, budget);
        while (!rc && fed - n < need) {
            tokens[fed] = pad;
            rc = keryx_vk_trace_feed(h, tokens + fed, fed, 1, n);
            ++fed;
        }
    }
    const int ended = ggml_backend_vk_keryx_trace_end(h->gpu);
    if (rc || ended) return keryx_vk_fail(h, "Vulkan traced generation failed", rc ? rc : -5);
    out[written] = 0;
    *n_prompt_out = n;
    *n_fed_out = fed;
    return written;
} catch (const std::exception& e) {
    keryx_vk_trace_error = std::string("Vulkan trace operation failed: ") + e.what();
    return -5;
} catch (...) {
    keryx_vk_trace_error = "Vulkan trace operation failed with an unknown native exception";
    return -5;
}

// Token ids of `text` (no BOS), special tokens parsed when `parse_special`. Returns the count, or
// -1 (arguments), -6 (buffer).
int keryx_llama_tokenize(KeryxLlama* h, const char* text, int len, int parse_special, int32_t* out, int cap) try {
    if (!h || !h->model || !text || len < 0 || !out) return -1;
    const int n = llama_tokenize(llama_model_get_vocab(h->model), text, len, out, cap, false, parse_special != 0);
    return n < 0 ? -6 : n;
} catch (const std::exception& e) {
    keryx_vk_trace_error = std::string("Vulkan trace operation failed: ") + e.what();
    return -5;
} catch (...) {
    keryx_vk_trace_error = "Vulkan trace operation failed with an unknown native exception";
    return -5;
}

// Traced evaluation of `tokens` as a prompt with nothing generated (a decision request); read the
// trace with keryx_llama_trace_read. 0 ok, -1 arguments, -2 context, -3 decode, -5 trace.
int keryx_llama_trace_tokens(KeryxLlama* h, const int32_t* tokens, int n_tokens) try {
    if (!h || !h->trace || !h->trace->configured || !tokens || n_tokens <= 0) return -1;
    std::lock_guard<std::mutex> guard(h->gen_lock);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(h->model));
    for (int i = 0; i < n_tokens; ++i) {
        if (tokens[i] < 0 || tokens[i] >= n_vocab) return -1;
    }
    if ((uint64_t)n_tokens + 16 > h->trace->max_ctx) return keryx_vk_fail(nullptr, "Prompt exceeds the Vulkan traced context", -2);
    int rc = keryx_vk_trace_context(h);
    if (rc) return rc;
    if (ggml_backend_vk_keryx_trace_begin(h->gpu)) return keryx_vk_fail(h, "Cannot begin Vulkan trace");
    h->trace->decision_ok = h->trace->decision;
    rc = keryx_vk_trace_feed(h, tokens, 0, (uint32_t)n_tokens, (uint32_t)n_tokens);
    const int ended = ggml_backend_vk_keryx_trace_end(h->gpu);
    if (rc || ended) {
        h->trace->decision_ok = false;
        return keryx_vk_fail(h, "Vulkan traced evaluation failed", rc ? rc : -5);
    }
    return 0;
} catch (const std::exception& e) {
    keryx_vk_trace_error = std::string("Vulkan trace operation failed: ") + e.what();
    return -5;
} catch (...) {
    keryx_vk_trace_error = "Vulkan trace operation failed with an unknown native exception";
    return -5;
}

// Decision-head rows of the last prompt fed to a decision model by keryx_llama_trace_tokens: the
// marker positions, then the last position. Returns the row width, -1 (arguments or not a decision
// model), -6 (buffers).
int keryx_llama_decision_rows(KeryxLlama* h, uint32_t* positions, int pos_cap, float* rows, size_t rows_cap, int* n_rows) try {
    if (!h || !h->trace || !n_rows) return -1;
    std::lock_guard<std::mutex> guard(h->gen_lock);
    if (!h->trace->decision || !h->trace->decision_ok) return -1;
    const int width = llama_model_n_embd_out(h->model);
    const int n = (int)h->trace->decision_pos.size();
    *n_rows = n;
    if (!positions || !rows || n > pos_cap || h->trace->decision_rows.size() > rows_cap) return -6;
    memcpy(positions, h->trace->decision_pos.data(), (size_t)n * sizeof(uint32_t));
    memcpy(rows, h->trace->decision_rows.data(), h->trace->decision_rows.size() * sizeof(float));
    return width;
} catch (const std::exception& e) {
    keryx_vk_trace_error = std::string("Vulkan trace operation failed: ") + e.what();
    return -5;
} catch (...) {
    keryx_vk_trace_error = "Vulkan trace operation failed with an unknown native exception";
    return -5;
}

// Logits of tokens `ids` at the last position of the last prompt fed to a plain model. Returns 0,
// -1 (arguments or a pointer-head model), -6 (no logits).
int keryx_llama_last_logits(KeryxLlama* h, const int32_t* ids, int n, float* out) try {
    if (!h || !h->trace || !ids || !out || n <= 0) return -1;
    std::lock_guard<std::mutex> guard(h->gen_lock);
    if (!h->ctx || h->trace->decision) return -1;
    const float* l = llama_get_logits_ith(h->ctx, -1);
    if (!l) return -6;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(h->model));
    for (int i = 0; i < n; ++i) {
        if (ids[i] < 0 || ids[i] >= n_vocab) return -1;
        out[i] = l[ids[i]];
    }
    return 0;
} catch (const std::exception& e) {
    keryx_vk_trace_error = std::string("Vulkan trace operation failed: ") + e.what();
    return -5;
} catch (...) {
    keryx_vk_trace_error = "Vulkan trace operation failed with an unknown native exception";
    return -5;
}

// Pre-0.16.2 entry point: NUL-terminated `prompt`/`rest` (a NUL byte ends them).
int keryx_llama_generate_traced(KeryxLlama* h, const char* prompt, const int32_t* prefix, int n_prefix,
                               int head_tokens, const char* rest, int max_tokens, char* out, int cap,
                               int32_t* tokens, int tokens_cap, int* n_prompt_out, int* n_fed_out,
                               int min_prompt, int answer_bytes_per_position) {
    if (!prompt || (n_prefix && !rest)) return -1;
    return keryx_llama_generate_traced_n(h, prompt, strlen(prompt), prefix, n_prefix, head_tokens, rest,
                                         (n_prefix && rest) ? strlen(rest) : 0, max_tokens, out, cap, tokens,
                                         tokens_cap, n_prompt_out, n_fed_out, min_prompt, answer_bytes_per_position);
}

int keryx_llama_replay_multi(KeryxLlama* h, const int32_t* tokens, int n_tokens, int n_prompt,
                            const uint32_t* pos, const uint32_t* leaf, uint32_t n_capture,
                            uint32_t slot_bytes, uint8_t* out, size_t out_cap, uint32_t* lens) try {
    if (!h || !h->trace || !tokens || n_tokens <= 0 || n_prompt <= 0 || n_prompt > n_tokens ||
        !pos || !leaf || !n_capture || n_capture > 32 || !slot_bytes || slot_bytes % 4 ||
        !out || !lens || out_cap < (uint64_t)n_capture * slot_bytes || (uint32_t)n_tokens > h->trace->max_ctx) return -1;
    std::lock_guard<std::mutex> guard(h->gen_lock);
    const uint32_t last = *std::max_element(pos, pos + n_capture);
    if (last >= (uint32_t)n_tokens) return -1;
    int rc = keryx_vk_trace_context(h);
    if (rc) return rc;
    rc = ggml_backend_vk_keryx_trace_begin(h->gpu);
    if (!rc) rc = ggml_backend_vk_keryx_trace_arm_captures(h->gpu, pos, leaf, n_capture, slot_bytes);
    if (!rc) rc = keryx_vk_replay_to(h, tokens, n_tokens, n_prompt, last);
    const int ended = ggml_backend_vk_keryx_trace_end(h->gpu);
    if (!rc && !ended) rc = ggml_backend_vk_keryx_trace_read_captures(h->gpu, out, out_cap, lens, n_capture);
    return rc || ended ? keryx_vk_fail(h, "Vulkan product replay failed") : 0;
} catch (const std::exception& e) {
    keryx_vk_trace_error = std::string("Vulkan trace operation failed: ") + e.what();
    return -5;
} catch (...) {
    keryx_vk_trace_error = "Vulkan trace operation failed with an unknown native exception";
    return -5;
}

int keryx_llama_vk_replay_sequence(KeryxLlama* h, const int32_t* tokens, int n_tokens, int n_prompt) try {
    if (!h || !h->trace || !tokens || n_tokens <= 0 || n_prompt <= 0 || n_prompt > n_tokens ||
        (uint32_t)n_tokens > h->trace->max_ctx) return -1;
    std::lock_guard<std::mutex> guard(h->gen_lock);
    int rc = keryx_vk_trace_context(h);
    if (rc) return rc;
    rc = ggml_backend_vk_keryx_trace_begin(h->gpu);
    if (!rc) rc = keryx_vk_replay_to(h, tokens, n_tokens, n_prompt, n_tokens - 1);
    const int ended = ggml_backend_vk_keryx_trace_end(h->gpu);
    return rc || ended ? keryx_vk_fail(h, "Vulkan sequence replay failed") : 0;
} catch (const std::exception& e) {
    keryx_vk_trace_error = std::string("Vulkan trace operation failed: ") + e.what();
    return -5;
} catch (...) {
    keryx_vk_trace_error = "Vulkan trace operation failed with an unknown native exception";
    return -5;
}

} // extern "C"

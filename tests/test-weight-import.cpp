#include "testing.h"

#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-mmap.h"
#include "llama-model-loader.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <system_error>
#include <vector>

namespace {

struct temp_file_guard {
    std::filesystem::path path;

    explicit temp_file_guard(const char * tag) {
        const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() / (std::string("test-weight-import-") + tag + "-" + std::to_string(now) + ".bin");
    }

    ~temp_file_guard() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

struct mock_range {
    uintptr_t first_page = 0;
    uintptr_t last_page  = 0;
    const uint8_t * host = nullptr;
    size_t size          = 0;
};

struct mock_layout {
    bool ok              = true;
    size_t zero_tail     = 0;
    size_t min_alignment = 16;
};

struct mock_importer_state {
    size_t page = 0;
    std::vector<mock_range> active_ranges;
    size_t import_calls = 0;
    size_t duplicate_page_rejections = 0;
    std::map<std::string, mock_layout> overrides;
    mock_layout default_layout;
};

static mock_importer_state * g_mock = nullptr;

struct mock_buffer_ctx {
    mock_importer_state * state = nullptr;
    const uint8_t * host        = nullptr;
    size_t size                 = 0;
};

static void mock_free_buffer(ggml_backend_buffer_t buffer) {
    auto * ctx = (mock_buffer_ctx *) buffer->context;
    if (ctx && ctx->state) {
        auto & ranges = ctx->state->active_ranges;
        ranges.erase(std::remove_if(ranges.begin(), ranges.end(), [&](const mock_range & r) {
            return r.host == ctx->host && r.size == ctx->size;
        }), ranges.end());
    }
    delete ctx;
}

static void * mock_get_base(ggml_backend_buffer_t buffer) {
    auto * ctx = (mock_buffer_ctx *) buffer->context;
    return const_cast<uint8_t *>(ctx->host);
}

static void mock_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * t, void * dst, size_t off, size_t size) {
    auto * ctx = (mock_buffer_ctx *) buffer->context;
    const size_t delta = (uintptr_t) t->data - (uintptr_t) ctx->host;
    GGML_ASSERT(delta <= buffer->size && off <= buffer->size - delta && size <= buffer->size - delta - off);
    std::memcpy(dst, ctx->host + delta + off, size);
}

static bool mock_get_layout(ggml_backend_buffer_type_t buft, const ggml_tensor * t, size_t * zero_tail, size_t * min_alignment) {
    GGML_UNUSED(buft);
    GGML_ASSERT(g_mock);
    if (!t) {
        return g_mock->default_layout.ok;
    }
    mock_layout layout = g_mock->default_layout;
    auto it = g_mock->overrides.find(t->name);
    if (it != g_mock->overrides.end()) {
        layout = it->second;
    }
    if (!layout.ok) {
        return false;
    }
    if (zero_tail) {
        *zero_tail = layout.zero_tail;
    }
    if (min_alignment) {
        *min_alignment = layout.min_alignment;
    }
    return true;
}

static ggml_backend_buffer_t mock_import_range(ggml_backend_buffer_type_t buft, const void * base, size_t size) {
    GGML_ASSERT(g_mock);
    ++g_mock->import_calls;
    if (!base || !size) {
        return nullptr;
    }
    const uintptr_t addr = (uintptr_t) base;
    if (addr % g_mock->page != 0) {
        return nullptr;
    }
    const uintptr_t first_page = addr / g_mock->page;
    const uintptr_t last_page  = (addr + size - 1) / g_mock->page + 1;
    for (const auto & r : g_mock->active_ranges) {
        if (r.first_page < last_page && first_page < r.last_page) {
            ++g_mock->duplicate_page_rejections;
            return nullptr;
        }
    }

    auto * ctx = new mock_buffer_ctx { g_mock, (const uint8_t *) base, size };
    g_mock->active_ranges.push_back({ first_page, last_page, (const uint8_t *) base, size });

    ggml_backend_buffer_i iface {};
    iface.free_buffer = mock_free_buffer;
    iface.get_base    = mock_get_base;
    iface.get_tensor  = mock_get_tensor;
    return ggml_backend_buffer_init(buft, iface, ctx, size);
}

static ggml_backend_meta_split_state test_meta_split_state(const ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    ggml_backend_meta_split_state state {};
    state.axis       = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    state.n_segments = 1;
    state.nr[0]      = 1;
    return state;
}

static void test_meta_device_fallback(testing & test) {
    auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        test.skip("no CPU backend device available");
        return;
    }

    ggml_backend_dev_t sub_devs[] = { cpu_dev };
    auto * meta_dev = ggml_backend_meta_device(sub_devs, 1, test_meta_split_state, nullptr);
    if (!test.assert_true("meta device created", meta_dev != nullptr)) {
        return;
    }
    test.assert_true("meta device has no registry", ggml_backend_dev_backend_reg(meta_dev) == nullptr);

    auto * meta_buft = ggml_backend_dev_buffer_type(meta_dev);
    if (!test.assert_true("meta buft available", meta_buft != nullptr)) {
        return;
    }

    ggml_context_ptr ctx(ggml_init({ 65536, nullptr, true }));
    auto * tensor = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 16);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), meta_buft));
    if (!test.assert_true("meta regular alloc succeeds", buf != nullptr)) {
        return;
    }

    std::vector<float> src(16);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = float(i + 1) * 1.25f;
    }
    ggml_backend_tensor_set(tensor, src.data(), 0, src.size() * sizeof(float));

    std::vector<float> dst(16, 0.0f);
    ggml_backend_tensor_get(tensor, dst.data(), 0, dst.size() * sizeof(float));
    test.assert_true("meta tensor round-trip matches", dst == src);
}

static void test_loader_cross_context_and_alignment(testing & test) {
    const size_t page = llama_file_view::page_size();
    if (!page) {
        test.skip("llama_file_view is unavailable on this platform");
        return;
    }

    temp_file_guard tmp("gguf");
    const std::string gguf_path = tmp.path.string();

    struct tensor_spec {
        std::string name;
        ggml_type type;
        int64_t ne0;
        int64_t ne1;
        uint8_t fill;
    };
    const int64_t f32_per_page = int64_t(page / sizeof(float));
    // Tensor layout in file (with GGUF 32-byte alignment):
    // - t_a, t_b, t_tail share page P0 (t_b has offset % 128 != 0)
    // - t_pad_page spans 2 pages so t_c and t_d land on a disjoint later run
    // - t_unalign and t_reject exercise alignment and layout fallbacks
    const std::vector<tensor_spec> specs = {
        { "t_a",        GGML_TYPE_F32,  8,                1, 0x21 },
        { "t_b",        GGML_TYPE_F16,  16,               1, 0x32 },
        { "t_tail",     GGML_TYPE_Q4_0, 32,               1, 0x43 },
        { "t_pad_page", GGML_TYPE_F32,  2 * f32_per_page, 1, 0x54 },
        { "t_c",        GGML_TYPE_Q4_1, 64,               1, 0x65 },
        { "t_d",        GGML_TYPE_Q8_0, 64,               1, 0x76 },
        { "t_unalign",  GGML_TYPE_F32,  8,                1, 0x87 },
        { "t_reject",   GGML_TYPE_F32,  8,                1, 0x98 },
    };

    gguf_context * gctx = gguf_init_empty();
    if (!test.assert_true("gguf_init_empty", gctx != nullptr)) {
        return;
    }
    gguf_set_val_str(gctx, "general.architecture", "llama");
    gguf_set_val_u32(gctx, "general.alignment", 32);

    ggml_context_ptr write_ctx(ggml_init({ 1024 * 1024, nullptr, false }));
    std::map<std::string, std::vector<uint8_t>> expected_bytes;
    for (const auto & s : specs) {
        auto * tensor = ggml_new_tensor_2d(write_ctx.get(), s.type, s.ne0, s.ne1);
        ggml_set_name(tensor, s.name.c_str());
        const size_t nbytes = ggml_nbytes(tensor);
        std::vector<uint8_t> buf(nbytes);
        for (size_t i = 0; i < nbytes; ++i) {
            buf[i] = uint8_t((s.fill + i) & 0xFF);
        }
        std::memcpy(tensor->data, buf.data(), nbytes);
        expected_bytes[s.name] = std::move(buf);
        gguf_add_tensor(gctx, tensor);
    }
    test.assert_true("write synthetic gguf", gguf_write_to_file(gctx, gguf_path.c_str(), false));
    gguf_free(gctx);

    std::vector<std::string> splits;
    llama_model_loader ml(nullptr, nullptr, nullptr, gguf_path, splits, nullptr,
        LLAMA_LOAD_MODE_MMAP, false, false, false, nullptr, nullptr);
    ml.init_mappings(false, nullptr);

    const auto * w_a = ml.get_weight("t_a");
    const auto * w_b = ml.get_weight("t_b");
    const auto * w_c = ml.get_weight("t_c");
    const auto * w_d = ml.get_weight("t_d");
    const auto * w_u = ml.get_weight("t_unalign");
    if (!test.assert_true("lookup synthetic weights", w_a && w_b && w_c && w_d && w_u)) {
        return;
    }
    test.assert_true("t_a and t_b share page", w_a->offs / page == w_b->offs / page);
    test.assert_true("t_b is 32B aligned but not 128B aligned", w_b->offs % 32 == 0 && w_b->offs % 128 != 0);
    test.assert_true("t_c is on a later page", w_c->offs / page > w_a->offs / page);

    size_t strict_align = 64;
    while (strict_align < page && w_u->offs % strict_align == 0) {
        strict_align *= 2;
    }
    test.assert_true("strict_align rejects t_unalign", w_u->offs % strict_align != 0);

    mock_importer_state state;
    state.page = page;
    state.overrides["t_tail"]    = { true,  128, 16 };
    state.overrides["t_unalign"] = { true,  0,   strict_align };
    state.overrides["t_reject"]  = { false, 0,   16 };
    g_mock = &state;

    auto * cpu_buft = ggml_backend_cpu_buffer_type();

    // Meta device (no registry) and nullptr buft must safely return false.
    {
        ggml_context_ptr meta_ctx(ggml_init({ 65536, nullptr, true }));
        llama_file_views meta_views;
        std::vector<ggml_backend_buffer_ptr> meta_bufs;
        if (auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
            ggml_backend_dev_t sub_devs[] = { cpu_dev };
            auto * meta_dev = ggml_backend_meta_device(sub_devs, 1, test_meta_split_state, nullptr);
            auto * meta_buft = ggml_backend_dev_buffer_type(meta_dev);
            test.assert_true("meta buft returns false", !ml.bind_mapped_weights(meta_ctx.get(), meta_buft, meta_bufs, meta_views));
        }
        test.assert_true("null buft returns false", !ml.bind_mapped_weights(meta_ctx.get(), nullptr, meta_bufs, meta_views));
    }

    ggml_context_ptr ctx1(ggml_init({ 65536, nullptr, true }));
    auto * t_a = ggml_dup_tensor(ctx1.get(), ml.get_tensor_meta("t_a"));
    ggml_set_name(t_a, "t_a");

    ggml_context_ptr ctx2(ggml_init({ 65536, nullptr, true }));
    auto dup_in_ctx2 = [&](const char * name) {
        auto * tensor = ggml_dup_tensor(ctx2.get(), ml.get_tensor_meta(name));
        ggml_set_name(tensor, name);
        return tensor;
    };
    auto * t_b       = dup_in_ctx2("t_b");
    auto * t_tail    = dup_in_ctx2("t_tail");
    auto * t_c       = dup_in_ctx2("t_c");
    auto * t_d       = dup_in_ctx2("t_d");
    auto * t_unalign = dup_in_ctx2("t_unalign");
    auto * t_reject  = dup_in_ctx2("t_reject");

    // Ensure buffers are destroyed before views and ml.mappings.
    llama_file_views views;
    std::vector<ggml_backend_buffer_ptr> bufs1;
    std::vector<ggml_backend_buffer_ptr> bufs2;

    test.assert_true("ctx1 all mapped", ml.bind_mapped_weights(ctx1.get(), cpu_buft, bufs1, views, mock_get_layout, mock_import_range));
    test.assert_true("t_a mapped", ml.mapped_weights.count(t_a) != 0);
    test.assert_equal(size_t(1), bufs1.size());
    test.assert_equal(size_t(0), views.size());
    test.assert_equal(size_t(1), state.import_calls);

    const size_t calls_before_ctx2 = state.import_calls;
    test.assert_true("ctx2 partial mapped", !ml.bind_mapped_weights(ctx2.get(), cpu_buft, bufs2, views, mock_get_layout, mock_import_range));
    test.assert_equal(size_t(1), state.duplicate_page_rejections);
    test.assert_equal(size_t(3), state.import_calls - calls_before_ctx2);
    test.assert_equal(size_t(1), views.size());
    test.assert_equal(size_t(2), bufs2.size());

    test.assert_true("t_b fell back on duplicate page rejection", ml.mapped_weights.count(t_b) == 0);
    test.assert_true("t_tail mapped via private tail view", ml.mapped_weights.count(t_tail) != 0);
    test.assert_true("t_c mapped", ml.mapped_weights.count(t_c) != 0);
    test.assert_true("t_d mapped", ml.mapped_weights.count(t_d) != 0);
    test.assert_true("t_unalign fell back", ml.mapped_weights.count(t_unalign) == 0);
    test.assert_true("t_reject fell back", ml.mapped_weights.count(t_reject) == 0);
    test.assert_true("t_c and t_d share merged buffer", t_c->buffer == t_d->buffer);

    ggml_backend_buffer_ptr fallback_buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx2.get(), cpu_buft));
    if (!test.assert_true("fallback alloc succeeds", fallback_buf != nullptr)) {
        g_mock = nullptr;
        return;
    }

    const size_t expected_min = w_a->offs - (w_a->offs % page);
    const size_t expected_max = w_d->offs + ggml_nbytes(t_d);
    test.assert_true("mmaps_used lower bound protects t_a", ml.mmaps_used.at(0).first <= expected_min);
    test.assert_true("mmaps_used upper bound protects t_d", ml.mmaps_used.at(0).second >= expected_max);

    std::vector<ggml_backend_buffer_t> raw1 = { bufs1[0].get() };
    std::vector<ggml_backend_buffer_t> raw2 = { fallback_buf.get() };
    for (auto & b : bufs2) {
        raw2.push_back(b.get());
    }

    ggml_context_ptr ctx3(ggml_init({ 65536, nullptr, true }));
    auto * t_pad = ggml_dup_tensor(ctx3.get(), ml.get_tensor_meta("t_pad_page"));
    ggml_set_name(t_pad, "t_pad_page");
    ggml_backend_buffer_ptr pad_buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx3.get(), cpu_buft));
    std::vector<ggml_backend_buffer_t> raw3 = { pad_buf.get() };

    test.assert_true("load_all_data ctx1", ml.load_all_data(ctx1.get(), raw1, nullptr, nullptr, nullptr));
    test.assert_true("load_all_data ctx2", ml.load_all_data(ctx2.get(), raw2, nullptr, nullptr, nullptr));
    test.assert_true("load_all_data ctx3", ml.load_all_data(ctx3.get(), raw3, nullptr, nullptr, nullptr));

    auto verify_tensor = [&](ggml_tensor * tensor, const std::string & name) {
        const auto & exp = expected_bytes.at(name);
        std::vector<uint8_t> got(exp.size());
        ggml_backend_tensor_get(tensor, got.data(), 0, got.size());
        test.assert_true("tensor bytes match: " + name, got == exp);
    };
    verify_tensor(t_a, "t_a");
    verify_tensor(t_b, "t_b");
    verify_tensor(t_tail, "t_tail");
    verify_tensor(t_c, "t_c");
    verify_tensor(t_d, "t_d");
    verify_tensor(t_unalign, "t_unalign");
    verify_tensor(t_reject, "t_reject");
    verify_tensor(t_pad, "t_pad_page");

    const auto * tail_ptr = (const uint8_t *) t_tail->data;
    const size_t tail_bytes = ggml_nbytes(t_tail);
    test.assert_true("t_tail zero tail cleared",
        std::all_of(tail_ptr + tail_bytes, tail_ptr + tail_bytes + 128, [](uint8_t b) { return b == 0; }));

    bufs2.clear();
    bufs1.clear();
    test.assert_true("all mock ranges unregistered", state.active_ranges.empty());
    g_mock = nullptr;
}

static void test_backend_weight_import_if_enabled(testing & test) {
    const size_t page = llama_file_view::page_size();
    if (!page) {
        test.skip("llama_file_view is unavailable on this platform");
        return;
    }

    ggml_backend_dev_t dev = nullptr;
    ggml_backend_weight_import_layout_t get_layout = nullptr;
    ggml_backend_import_weight_range_t import_range = nullptr;

    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * cand = ggml_backend_dev_get(i);
        auto * reg = cand ? ggml_backend_dev_backend_reg(cand) : nullptr;
        auto * buft = cand ? ggml_backend_dev_buffer_type(cand) : nullptr;
        if (!reg || !buft) {
            continue;
        }
        auto gl = (ggml_backend_weight_import_layout_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_weight_import_layout");
        auto ir = (ggml_backend_import_weight_range_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_import_weight_range");
        if (gl && ir && gl(buft, nullptr, nullptr, nullptr)) {
            dev = cand;
            get_layout = gl;
            import_range = ir;
            break;
        }
    }

    if (!dev) {
        test.skip("no backend device with weight import enabled");
        return;
    }

    auto * buft = ggml_backend_dev_buffer_type(dev);
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    test.assert_true("cpu buft rejected by backend layout probe", !get_layout(ggml_backend_cpu_buffer_type(), nullptr, nullptr, nullptr));

    {
        ggml_context_ptr layout_ctx(ggml_init({ 65536, nullptr, true }));
        for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
            const int64_t ne0 = ggml_is_quantized(type) ? 256 : 64;
            auto * tensor = ggml_new_tensor_2d(layout_ctx.get(), type, ne0, 4);
            size_t zero_tail = 999;
            size_t min_alignment = 0;
            test.assert_true("quant/float layout supported", get_layout(buft, tensor, &zero_tail, &min_alignment));
            test.assert_true("min_alignment is non-zero", min_alignment > 0 && page % min_alignment == 0);
            test.assert_equal(ggml_backend_buft_get_alloc_size(buft, tensor) - ggml_nbytes(tensor), zero_tail);
        }
        auto * base_t = ggml_new_tensor_2d(layout_ctx.get(), GGML_TYPE_F32, 16, 4);
        auto * transposed = ggml_transpose(layout_ctx.get(), base_t);
        test.assert_true("non-contiguous tensor rejected", !get_layout(buft, transposed, nullptr, nullptr));
    }

    temp_file_guard tmp("raw");
    const size_t file_bytes = page - 128;
    const size_t tail = 210;
    std::vector<uint8_t> bytes(file_bytes, 0x5a);
    {
        std::ofstream out(tmp.path, std::ios::binary);
        out.write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
        test.assert_true("write temp raw file", bool(out));
    }

    llama_file file(tmp.path.string().c_str(), "rb");
    llama_file_views views;
    auto view = llama_file_view::map(file.file_id(), 0, file_bytes, tail);
    if (!test.assert_true("map EOF private view", view != nullptr)) {
        return;
    }
    ggml_backend_buffer_ptr mapped(import_range(buft, view->base, view->size));
    if (!test.assert_true("import EOF private view", mapped != nullptr)) {
        return;
    }
    views.push_back(std::move(view));

    auto * mapped_buft = ggml_backend_buffer_get_type(mapped.get());
    test.assert_true("mapped buft distinct from default buft", mapped_buft != buft);
    test.assert_true("device supports mapped buft", ggml_backend_dev_supports_buft(dev, mapped_buft));
    ggml_backend_buffer_ptr delegated(ggml_backend_buft_alloc_buffer(mapped_buft, 128));
    test.assert_true("mapped buft delegates alloc_buffer to writable default buft",
        delegated != nullptr && ggml_backend_buffer_get_type(delegated.get()) == buft);

    ggml_context_ptr ctx(ggml_init({ 65536, nullptr, true }));
    auto * tensor = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, file_bytes + tail);
    test.assert_true("bind tensor on imported buffer",
        ggml_backend_tensor_alloc(mapped.get(), tensor, ggml_backend_buffer_get_base(mapped.get())) == GGML_STATUS_SUCCESS);

    std::vector<uint8_t> expected(file_bytes + tail, 0);
    std::fill_n(expected.begin(), file_bytes, uint8_t(0x5a));

    std::vector<uint8_t> got_sync(expected.size(), 0);
    ggml_backend_tensor_get(tensor, got_sync.data(), 0, got_sync.size());
    test.assert_true("sync get_tensor matches EOF + zero tail", got_sync == expected);

    std::vector<uint8_t> got_async(expected.size(), 0);
    ggml_backend_tensor_get_async(backend.get(), tensor, got_async.data(), 0, got_async.size());
    ggml_backend_synchronize(backend.get());
    test.assert_true("async get_tensor matches EOF + zero tail", got_async == expected);

    // Run graph ops reading directly from imported read-only weight buffers (MUL_MAT, DUP, dim-3 CONCAT, and F16 cuBLAS MUL_MAT).
    {
        temp_file_guard tmp_w("f32");
        const float w_vals[8] = { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f };
        {
            std::ofstream out(tmp_w.path, std::ios::binary);
            out.write(reinterpret_cast<const char *>(w_vals), sizeof(w_vals));
            test.assert_true("write temp f32 weight file", bool(out));
        }

        temp_file_guard tmp_f16("f16");
        std::vector<ggml_fp16_t> w_f16_vals(16 * 4);
        for (int r = 0; r < 4; ++r) {
            const ggml_fp16_t v = ggml_fp32_to_fp16(float(r + 1));
            for (int k = 0; k < 16; ++k) {
                w_f16_vals[r * 16 + k] = v;
            }
        }
        {
            std::ofstream out(tmp_f16.path, std::ios::binary);
            out.write(reinterpret_cast<const char *>(w_f16_vals.data()), w_f16_vals.size() * sizeof(ggml_fp16_t));
            test.assert_true("write temp f16 weight file", bool(out));
        }

        llama_file w_file(tmp_w.path.string().c_str(), "rb");
        auto w_view = llama_file_view::map(w_file.file_id(), 0, sizeof(w_vals), 0);
        if (!test.assert_true("map f32 weight view", w_view != nullptr)) {
            return;
        }
        ggml_backend_buffer_ptr w_mapped(import_range(buft, w_view->base, w_view->size));
        if (!test.assert_true("import f32 weight view", w_mapped != nullptr)) {
            return;
        }
        ggml_backend_buffer_set_usage(w_mapped.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        llama_file w_f16_file(tmp_f16.path.string().c_str(), "rb");
        auto w_f16_view = llama_file_view::map(w_f16_file.file_id(), 0, w_f16_vals.size() * sizeof(ggml_fp16_t), 0);
        if (!test.assert_true("map f16 weight view", w_f16_view != nullptr)) {
            return;
        }
        ggml_backend_buffer_ptr w_f16_mapped(import_range(buft, w_f16_view->base, w_f16_view->size));
        if (!test.assert_true("import f16 weight view", w_f16_mapped != nullptr)) {
            return;
        }
        ggml_backend_buffer_set_usage(w_f16_mapped.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        ggml_context_ptr w_ctx(ggml_init({ 8192, nullptr, true }));
        auto * w = ggml_new_tensor_2d(w_ctx.get(), GGML_TYPE_F32, 4, 2);
        test.assert_true("bind f32 weight on imported buffer",
            ggml_backend_tensor_alloc(w_mapped.get(), w, ggml_backend_buffer_get_base(w_mapped.get())) == GGML_STATUS_SUCCESS);

        auto * w_f16 = ggml_new_tensor_2d(w_ctx.get(), GGML_TYPE_F16, 16, 4);
        test.assert_true("bind f16 weight on imported buffer",
            ggml_backend_tensor_alloc(w_f16_mapped.get(), w_f16, ggml_backend_buffer_get_base(w_f16_mapped.get())) == GGML_STATUS_SUCCESS);

        ggml_context_ptr c_ctx(ggml_init({ 65536, nullptr, true }));
        auto * x = ggml_new_tensor_2d(c_ctx.get(), GGML_TYPE_F32, 4, 1);
        auto * y = ggml_mul_mat(c_ctx.get(), w, x);
        auto * w_dup = ggml_dup(c_ctx.get(), w);
        auto * w_row1 = ggml_view_1d(c_ctx.get(), w, 4, 4 * sizeof(float));
        auto * w_row1_dup = ggml_dup(c_ctx.get(), w_row1);
        auto * w_cat = ggml_concat(c_ctx.get(), w, w_dup, 3);

        auto * x_f16 = ggml_new_tensor_2d(c_ctx.get(), GGML_TYPE_F16, 16, 4);
        auto * y_f16 = ggml_mul_mat(c_ctx.get(), w_f16, x_f16);

        test.assert_true("device supports MUL_MAT on mapped weight", ggml_backend_dev_supports_op(dev, y));
        test.assert_true("device supports DUP on mapped weight", ggml_backend_dev_supports_op(dev, w_dup));
        test.assert_true("device supports dim-3 CONCAT on mapped weight", ggml_backend_dev_supports_op(dev, w_cat));
        test.assert_true("device supports F16 MUL_MAT on mapped weight", ggml_backend_dev_supports_op(dev, y_f16));

        ggml_backend_buffer_ptr c_buf(ggml_backend_alloc_ctx_tensors_from_buft(c_ctx.get(), buft));
        if (!test.assert_true("alloc compute tensors on default buft", c_buf != nullptr)) {
            return;
        }
        const float x_vals[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
        ggml_backend_tensor_set(x, x_vals, 0, sizeof(x_vals));

        std::vector<ggml_fp16_t> x_f16_vals(16 * 4);
        for (int c = 0; c < 4; ++c) {
            const ggml_fp16_t v = ggml_fp32_to_fp16(float(c + 1));
            for (int k = 0; k < 16; ++k) {
                x_f16_vals[c * 16 + k] = v;
            }
        }
        ggml_backend_tensor_set(x_f16, x_f16_vals.data(), 0, x_f16_vals.size() * sizeof(ggml_fp16_t));

        ggml_context_ptr g_ctx(ggml_init({ ggml_graph_overhead(), nullptr, false }));
        auto * gf = ggml_new_graph(g_ctx.get());
        ggml_build_forward_expand(gf, y);
        ggml_build_forward_expand(gf, w_row1_dup);
        ggml_build_forward_expand(gf, w_cat);
        ggml_build_forward_expand(gf, y_f16);
        test.assert_true("graph_compute with mapped weights succeeds",
            ggml_backend_graph_compute(backend.get(), gf) == GGML_STATUS_SUCCESS);

        float y_vals[2] = { 0.0f, 0.0f };
        ggml_backend_tensor_get(y, y_vals, 0, sizeof(y_vals));
        test.assert_true("MUL_MAT output matches expected dot products", y_vals[0] == 30.0f && y_vals[1] == 70.0f);

        float dup_vals[8] = {};
        ggml_backend_tensor_get(w_dup, dup_vals, 0, sizeof(dup_vals));
        test.assert_true("DUP from mapped weight matches", std::memcmp(dup_vals, w_vals, sizeof(w_vals)) == 0);

        float row1_vals[4] = {};
        ggml_backend_tensor_get(w_row1_dup, row1_vals, 0, sizeof(row1_vals));
        test.assert_true("DUP from mapped weight view matches", std::memcmp(row1_vals, w_vals + 4, sizeof(row1_vals)) == 0);

        float cat_vals[16] = {};
        ggml_backend_tensor_get(w_cat, cat_vals, 0, sizeof(cat_vals));
        test.assert_true("dim-3 CONCAT from mapped weight matches",
            std::memcmp(cat_vals, w_vals, sizeof(w_vals)) == 0 &&
            std::memcmp(cat_vals + 8, w_vals, sizeof(w_vals)) == 0);

        float y_f16_vals[16] = {};
        ggml_backend_tensor_get(y_f16, y_f16_vals, 0, sizeof(y_f16_vals));
        bool f16_ok = true;
        for (int c = 0; c < 4; ++c) {
            for (int r = 0; r < 4; ++r) {
                if (y_f16_vals[c * 4 + r] != float(16 * (r + 1) * (c + 1))) {
                    f16_ok = false;
                }
            }
        }
        test.assert_true("F16 MUL_MAT (cuBLAS) on mapped weight matches", f16_ok);
        ggml_backend_synchronize(backend.get());
    }
}

} // namespace

int main() {
    ggml_backend_load_all();

    testing t;
    t.test("meta_device_fallback", test_meta_device_fallback);
    t.test("loader_cross_context_and_alignment", test_loader_cross_context_and_alignment);
    t.test("backend_weight_import_if_enabled", test_backend_weight_import_if_enabled);
    return t.summary();
}

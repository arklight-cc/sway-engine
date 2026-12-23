// Omni W2V 300M, first 12 layers (layer-12 features), on GGML: CUDA / Vulkan / CPU from one code.
// Same computation as omni_w2v.load_omni (HF Wav2Vec2Model, stable layer norm, final LN = Identity).
// Weights: scripts/omni_to_gguf.py.  Licence: AGPL-3.0-or-later (this file); ggml is MIT.
//
//   omni_ggml <model.gguf> <device> <in.f32> <out.f32> [-b B] [-t threads] [-r repeats]
//     device: CUDA0 | Vulkan0 | Vulkan1 | CPU   (names as ggml lists them; "list" prints them)
//     in.f32: B windows of equal length, raw float32, already normalised ((x-mean)/std per window)
//     out.f32: [B, F, 1024] float32
//     -r N: run N more times and print the median time (the first run builds and warms up)
//
//   omni_ggml serve <model.gguf> <device> [-t threads]       resident mode (one process, many calls)
//     Binary frames on stdin/stdout, all fields little-endian uint32 unless said otherwise; logs only on stderr.
//     After loading, the server writes one READY frame.  Requests are answered in order, one at a time.
//     request  (20 bytes + data): "OMNI" | op | flags | B | T | B*T float32 PCM (16 kHz, window b at b*T)
//        op 1 = ENCODE, op 2 = SHUTDOWN (answered with an OK frame with B=F=0, then exit 0).  EOF on stdin = shutdown.
//        flags bit 0 = NORMALISE: each window (x-mean)/(std+1e-7) here (as rt_core does); else sent as is.
//     response (20 bytes + data): "OMNI" | status | B | F | compute_us | then
//        status 0: B*F*1024 float32 features (layer 12, 20 ms frames, window b at b*F*1024)
//        status !=0: uint32 n + n bytes UTF-8 message.  1 = bad frame (the stream is out of step: the server exits 1
//        after sending it), 2 = bad argument (B, T, op; the server keeps going), 3 = compute failed (keeps going).
//     READY frame: status 0, B = 0, F = 1024 (feature width), compute_us = load time in us.
//     compute_us = time spent inside the server for that call (normalise + upload + compute + download).
//
//   Built with -DOMNI_LIB (omni_lib.dll, ggml/CMakeLists.txt): the same model as a C API, no main / no stdio protocol
//     void * omni_open(gguf, device, threads)            -> handle, or NULL (message on stderr)
//     const float * omni_encode(h, x, B, T, normalise, &F) -> [B, F, 1024] float32, valid until the next call on h; NULL on failure
//     void omni_close(h)
//   x: B windows of T samples (window b at b*T); normalise != 0: (x-mean)/(std+1e-7) per window in double (as NORMALISE above).
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <fcntl.h>
#include <io.h>

#include <algorithm>
#include <memory>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// all matrix products accumulate in f32 (GPU backends otherwise may accumulate f16 weights in f16)
static ggml_tensor * mm(ggml_context * c, ggml_tensor * a, ggml_tensor * b) {
    ggml_tensor * y = ggml_mul_mat(c, a, b);
    ggml_prec_set_acc(y, GGML_PREC_F32);
    if (getenv("OMNI_SRC32")) ggml_prec_set_src(y, GGML_PREC_F32, 1);
    return y;
}

struct Omni {
    ggml_context * ctx_w = nullptr;
    gguf_context * gg = nullptr;
    ggml_backend_t be = nullptr, cpu = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_backend_sched_t sched = nullptr;
    int n_layer = 12, n_head = 16;
    float eps = 1e-5f;
    ggml_tensor * W(const char * n) const {
        ggml_tensor * t = ggml_get_tensor(ctx_w, n);
        if (!t) { fprintf(stderr, "missing tensor %s\n", n); exit(1); }
        return t;
    }
    ggml_tensor * W(const std::string & n) const { return W(n.c_str()); }
};

static bool load(Omni & m, const char * path, const char * dev, int threads) {
    gguf_init_params p = { /*no_alloc*/ true, /*ctx*/ &m.ctx_w };
    m.gg = gguf_init_from_file(path, p);
    if (!m.gg) { fprintf(stderr, "cannot read %s\n", path); return false; }
    m.n_layer = (int) gguf_get_val_u32(m.gg, gguf_find_key(m.gg, "omni.n_layer"));
    m.n_head  = (int) gguf_get_val_u32(m.gg, gguf_find_key(m.gg, "omni.n_head"));
    m.eps     = gguf_get_val_f32(m.gg, gguf_find_key(m.gg, "omni.eps"));

    m.be = ggml_backend_init_by_name(dev, nullptr);
    if (!m.be) { fprintf(stderr, "no device %s\n", dev); return false; }
    m.cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_cpu_set_n_threads(m.cpu, threads);
    if (strcmp(dev, "CPU") == 0) { ggml_backend_free(m.be); m.be = m.cpu; }

    m.buf = ggml_backend_alloc_ctx_tensors(m.ctx_w, m.be);
    FILE * f = fopen(path, "rb");
    std::vector<char> tmp;
    for (int64_t i = 0; i < gguf_get_n_tensors(m.gg); i++) {
        ggml_tensor * t = ggml_get_tensor(m.ctx_w, gguf_get_tensor_name(m.gg, i));
        size_t n = ggml_nbytes(t); tmp.resize(n);
        _fseeki64(f, (long long) (gguf_get_data_offset(m.gg) + gguf_get_tensor_offset(m.gg, i)), SEEK_SET);
        if (fread(tmp.data(), 1, n, f) != n) { fprintf(stderr, "short read\n"); return false; }
        ggml_backend_tensor_set(t, tmp.data(), 0, n);
    }
    fclose(f);

    ggml_backend_t bes[2] = { m.be, m.cpu };
    int nb = (m.be == m.cpu) ? 1 : 2;
    m.sched = ggml_backend_sched_new(bes, nullptr, nb, 8192, false, true);
    return true;
}

// x: [C, T, B] -> LayerNorm over C
static ggml_tensor * ln(ggml_context * c, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, float eps) {
    return ggml_add(c, ggml_mul(c, ggml_norm(c, x, eps), w), b);
}

// 1-D conv on x [C, T, B] (channels first); w [K, IC, OC]. Returns [OC, OT, B].
static ggml_tensor * conv(ggml_context * c, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, int stride, int pad) {
    ggml_tensor * xt = ggml_cont(c, ggml_permute(c, x, 1, 0, 2, 3));                 // [T, C, B]
    ggml_tensor * col = ggml_im2col(c, w, xt, stride, 0, pad, 0, 1, 0, false, GGML_TYPE_F32); // [K*IC, OT, B]
    ggml_tensor * w2 = ggml_reshape_2d(c, w, w->ne[0] * w->ne[1], w->ne[2]);         // [K*IC, OC]
    ggml_tensor * y = mm(c, w2, col);                                        // [OC, OT, B]
    return ggml_add(c, y, b);
}

static ggml_tensor * build(ggml_context * c, const Omni & m, ggml_tensor * wav) {
    // wav: [T, 1, B]
    const int64_t B = wav->ne[2];
    // feature extractor: 7 convs, each conv -> LayerNorm(channels) -> GELU
    static const int K[7] = { 10, 3, 3, 3, 3, 2, 2 }, S[7] = { 5, 2, 2, 2, 2, 2, 2 };
    ggml_tensor * x = nullptr;
    for (int i = 0; i < 7; i++) {
        std::string p = "fe." + std::to_string(i) + ".";
        ggml_tensor * w = m.W(p + "w");
        GGML_ASSERT(w->ne[0] == K[i]);
        if (i == 0) {
            ggml_tensor * col = ggml_im2col(c, w, wav, S[i], 0, 0, 0, 1, 0, false, GGML_TYPE_F32); // [10, OT, B]
            x = ggml_add(c, mm(c, ggml_reshape_2d(c, w, w->ne[0] * w->ne[1], w->ne[2]), col), m.W(p + "b"));
        } else {
            x = conv(c, x, w, m.W(p + "b"), S[i], 0);
        }
        x = ggml_gelu_erf(c, ln(c, x, m.W(p + "ln_w"), m.W(p + "ln_b"), m.eps));      // [512, T', B]
    }
    // feature projection
    x = ln(c, x, m.W("fp.ln_w"), m.W("fp.ln_b"), m.eps);
    x = ggml_add(c, mm(c, m.W("fp.w"), x), m.W("fp.b"));                   // [1024, F, B]
    const int64_t D = x->ne[0], F = x->ne[1];

    // positional conv: k=128, pad 64, 16 groups of 64, drop the last frame, GELU
    {
        ggml_tensor * pw = m.W("pos.w");                                               // [128, 64, 1024]
        const int64_t KP = pw->ne[0], G = D / pw->ne[1], CG = pw->ne[1];
        ggml_tensor * xt = ggml_cont(c, ggml_permute(c, x, 1, 0, 2, 3));              // [F, 1024, B]
        xt = ggml_reshape_3d(c, xt, F, CG, G * B);                                     // [F, 64, 16*B]  (group fastest)
        ggml_tensor * col = ggml_im2col(c, pw, xt, 1, 0, (int) KP / 2, 0, 1, 0, false, GGML_TYPE_F32); // [8192, F+1, 16*B]
        const int64_t OT = col->ne[1];
        col = ggml_reshape_4d(c, col, col->ne[0], OT, G, B);
        ggml_tensor * w3 = ggml_reshape_3d(c, pw, KP * CG, CG, G);                    // [8192, 64, 16]
        ggml_tensor * y = mm(c, w3, col);                                    // [64, F+1, 16, B]
        y = ggml_view_4d(c, y, CG, F, G, B, y->nb[1], y->nb[2], y->nb[3], 0);         // drop last frame
        y = ggml_cont(c, ggml_permute(c, y, 0, 2, 1, 3));                              // [64, 16, F, B]
        y = ggml_reshape_3d(c, y, D, F, B);
        y = ggml_gelu_erf(c, ggml_add(c, y, m.W("pos.b")));
        x = ggml_add(c, x, y);
    }

    const int64_t H = m.n_head, HD = D / H;
    const float scale = 1.0f / sqrtf((float) HD);
    for (int j = 0; j < m.n_layer; j++) {
        std::string p = "l" + std::to_string(j) + ".";
        ggml_tensor * h = ln(c, x, m.W(p + "ln1_w"), m.W(p + "ln1_b"), m.eps);
        ggml_tensor * q = ggml_add(c, mm(c, m.W(p + "q_w"), h), m.W(p + "q_b"));
        ggml_tensor * k = ggml_add(c, mm(c, m.W(p + "k_w"), h), m.W(p + "k_b"));
        ggml_tensor * v = ggml_add(c, mm(c, m.W(p + "v_w"), h), m.W(p + "v_b"));
        q = ggml_permute(c, ggml_reshape_4d(c, q, HD, H, F, B), 0, 2, 1, 3);           // [HD, F, H, B]
        k = ggml_permute(c, ggml_reshape_4d(c, k, HD, H, F, B), 0, 2, 1, 3);
        ggml_tensor * vt = ggml_cont(c, ggml_permute(c, ggml_reshape_4d(c, v, HD, H, F, B), 1, 2, 0, 3)); // [F, HD, H, B]
        ggml_tensor * kq = mm(c, k, q);                                      // [F_k, F_q, H, B]
        kq = ggml_soft_max_ext(c, kq, nullptr, scale, 0.0f);
        ggml_tensor * a = mm(c, vt, kq);                                     // [HD, F_q, H, B]
        a = ggml_cont(c, ggml_permute(c, a, 0, 2, 1, 3));                              // [HD, H, F, B]
        a = ggml_reshape_3d(c, a, D, F, B);
        a = ggml_add(c, mm(c, m.W(p + "o_w"), a), m.W(p + "o_b"));
        x = ggml_add(c, x, a);
        h = ln(c, x, m.W(p + "ln2_w"), m.W(p + "ln2_b"), m.eps);
        h = ggml_gelu_erf(c, ggml_add(c, mm(c, m.W(p + "ff1_w"), h), m.W(p + "ff1_b")));
        h = ggml_add(c, mm(c, m.W(p + "ff2_w"), h), m.W(p + "ff2_b"));
        x = ggml_add(c, x, h);
    }
    return x;                                                                          // [1024, F, B]
}

struct Graph {
    std::vector<uint8_t> meta;
    ggml_context * c = nullptr;
    ggml_tensor * wav = nullptr, * out = nullptr;
    ggml_cgraph * gf = nullptr;
    ~Graph() { if (c) ggml_free(c); }
};

static Graph * make_graph(const Omni & m, int64_t B, int64_t T) {
    Graph * g = new Graph;
    g->meta.resize(ggml_tensor_overhead() * 8192 + ggml_graph_overhead_custom(8192, false));
    ggml_init_params ip = { g->meta.size(), g->meta.data(), true };
    g->c = ggml_init(ip);
    g->wav = ggml_new_tensor_3d(g->c, GGML_TYPE_F32, T, 1, B);
    ggml_set_input(g->wav);
    g->out = build(g->c, m, g->wav);
    ggml_set_output(g->out);
    g->gf = ggml_new_graph_custom(g->c, 8192, false);
    ggml_build_forward_expand(g->gf, g->out);
    return g;
}

static bool run(Omni & m, Graph & g, const float * in, std::vector<float> & res) {
    ggml_backend_sched_reset(m.sched);
    if (!ggml_backend_sched_alloc_graph(m.sched, g.gf)) return false;
    ggml_backend_tensor_set(g.wav, in, 0, ggml_nbytes(g.wav));
    if (ggml_backend_sched_graph_compute(m.sched, g.gf) != GGML_STATUS_SUCCESS) return false;
    res.resize(ggml_nelements(g.out));
    ggml_backend_tensor_get(g.out, res.data(), 0, ggml_nbytes(g.out));
    return true;
}

static void free_model(Omni & m) {
    ggml_backend_sched_free(m.sched);
    ggml_backend_buffer_free(m.buf);
    if (m.be != m.cpu) ggml_backend_free(m.be);
    ggml_backend_free(m.cpu);
}


// ---- C API (omni_lib.dll) ----
static void normalise_windows(float * in, uint32_t B, uint32_t T) {
    for (uint32_t b = 0; b < B; b++) {
        float * x = in + (size_t) b * T; double s = 0, s2 = 0;
        for (uint32_t i = 0; i < T; i++) s += x[i];
        const double mu = s / T;
        for (uint32_t i = 0; i < T; i++) { double d = x[i] - mu; s2 += d * d; }
        const double sd = sqrt(s2 / T) + 1e-7;
        for (uint32_t i = 0; i < T; i++) x[i] = (float) ((x[i] - mu) / sd);
    }
}
#ifdef OMNI_LIB
struct OmniHandle { Omni m; std::vector<float> in, res; };
extern "C" __declspec(dllexport) void * omni_open(const char * gguf, const char * dev, int threads) {
    ggml_backend_load_all();
    OmniHandle * h = new OmniHandle;
    if (!load(h->m, gguf, dev, threads)) { delete h; return nullptr; }
    return h;
}
extern "C" __declspec(dllexport) const float * omni_encode(void * hp, const float * x, int B, int T, int normalise, int * F) {
    OmniHandle * h = (OmniHandle *) hp;
    if (!h || B < 1 || T < 400) return nullptr;
    h->in.assign(x, x + (size_t) B * T);
    if (normalise) normalise_windows(h->in.data(), B, T);
    std::unique_ptr<Graph> g(make_graph(h->m, B, T));      // fresh graph every call (see serve)
    if (!run(h->m, *g, h->in.data(), h->res)) return nullptr;
    *F = (int) g->out->ne[1];
    return h->res.data();
}
extern "C" __declspec(dllexport) void omni_close(void * hp) {
    OmniHandle * h = (OmniHandle *) hp;
    if (!h) return;
    free_model(h->m); delete h;
}
#else
// ---- resident mode ----
static const uint32_t MAGIC = 0x494E4D4F;  // "OMNI" as bytes O M N I
static bool rd(void * p, size_t n) { return fread(p, 1, n, stdin) == n; }
static void wr(const void * p, size_t n) { fwrite(p, 1, n, stdout); }
static void reply(uint32_t status, uint32_t B, uint32_t F, uint32_t us, const float * data, size_t n) {
    uint32_t h[5] = { MAGIC, status, B, F, us };
    wr(h, sizeof h);
    if (n) wr(data, n * 4);
    fflush(stdout);
}
static void reply_err(uint32_t status, const std::string & msg) {
    uint32_t h[5] = { MAGIC, status, 0, 0, 0 }, n = (uint32_t) msg.size();
    wr(h, sizeof h); wr(&n, 4); wr(msg.data(), n); fflush(stdout);
    fprintf(stderr, "omni_ggml: %s\n", msg.c_str());
}

static int serve(Omni & m) {
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
    std::vector<float> in, res;
    for (;;) {
        uint32_t h[5];
        size_t got = fread(h, 1, sizeof h, stdin);
        if (got == 0) break;                                                 // EOF: shut down
        if (got != sizeof h || h[0] != MAGIC) { reply_err(1, "bad frame header"); return 1; }
        const uint32_t op = h[1], flags = h[2], B = h[3], T = h[4];
        if (op == 2) { reply(0, 0, 0, 0, nullptr, 0); break; }
        const uint64_t n = (uint64_t) B * T;
        if (op != 1) { reply_err(1, "unknown op " + std::to_string(op)); return 1; }   // data length unknown
        if (n > (uint64_t) 64 * 16000 * 60) { reply_err(1, "frame too large"); return 1; }
        in.resize(n);
        if (n && !rd(in.data(), n * 4)) { reply_err(1, "short frame"); return 1; }
        if (B == 0 || T < 400) { reply_err(2, "need B >= 1 and T >= 400 samples, got B=" + std::to_string(B) + " T=" + std::to_string(T)); continue; }
        auto t0 = std::chrono::high_resolution_clock::now();
        if (flags & 1) normalise_windows(in.data(), B, T);
        // the graph is built fresh for every call (well under 1 ms): reusing one after ggml_backend_sched_reset
        // gave wrong results on CUDA and Vulkan from the second call on (CPU was fine)
        std::unique_ptr<Graph> g(make_graph(m, B, T));
        if (!run(m, *g, in.data(), res)) { reply_err(3, "compute failed"); continue; }
        auto t1 = std::chrono::high_resolution_clock::now();
        reply(0, B, (uint32_t) g->out->ne[1], (uint32_t) std::chrono::duration<double, std::micro>(t1 - t0).count(), res.data(), res.size());
    }
    return 0;
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    if (argc >= 2 && strcmp(argv[1], "list") == 0) {
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            printf("%s | %s\n", ggml_backend_dev_name(d), ggml_backend_dev_description(d));
        }
        return 0;
    }
    if (argc >= 4 && strcmp(argv[1], "serve") == 0) {
        int threads = 4;
        for (int i = 4; i + 1 < argc; i += 2) if (!strcmp(argv[i], "-t")) threads = atoi(argv[i + 1]);
        _setmode(_fileno(stdout), _O_BINARY);
        auto t0 = std::chrono::high_resolution_clock::now();
        Omni m;
        if (!load(m, argv[2], argv[3], threads)) { reply_err(1, "load failed"); return 1; }
        uint32_t us = (uint32_t) std::chrono::duration<double, std::micro>(std::chrono::high_resolution_clock::now() - t0).count();
        reply(0, 0, 1024, us, nullptr, 0);
        int rc = serve(m);
        free_model(m);
        return rc;
    }
    if (argc < 5) { fprintf(stderr, "usage: omni_ggml <model.gguf> <device> <in.f32> <out.f32> [-b B] [-t threads] [-r repeats]\n       omni_ggml serve <model.gguf> <device> [-t threads]\n       omni_ggml list\n"); return 1; }
    int B = 1, threads = 4, reps = 0;
    for (int i = 5; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "-b")) B = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "-t")) threads = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "-r")) reps = atoi(argv[i + 1]);
    }
    Omni m;
    if (!load(m, argv[1], argv[2], threads)) return 1;

    FILE * f = fopen(argv[3], "rb");
    if (!f) { fprintf(stderr, "cannot read %s\n", argv[3]); return 1; }
    std::vector<float> in;
    { float b[4096]; size_t n; while ((n = fread(b, 4, 4096, f)) > 0) in.insert(in.end(), b, b + n); }
    fclose(f);
    if (in.size() % B) { fprintf(stderr, "input length %zu not divisible by B=%d\n", in.size(), B); return 1; }
    const int64_t T = (int64_t) in.size() / B;
    std::vector<double> ms;
    std::vector<float> res;
    for (int r = 0; r <= reps; r++) {
        auto t0 = std::chrono::high_resolution_clock::now();
        std::unique_ptr<Graph> g(make_graph(m, B, T));
        if (!run(m, *g, in.data(), res)) { fprintf(stderr, "compute failed\n"); return 1; }
        auto t1 = std::chrono::high_resolution_clock::now();
        ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        if (r == 0) {
            FILE * o = fopen(argv[4], "wb"); fwrite(res.data(), 4, res.size(), o); fclose(o);
            fprintf(stderr, "out [%d, %lld, %lld]  first run %.1f ms  splits %d\n", B, (long long) g->out->ne[1], (long long) g->out->ne[0], ms[0],
                    ggml_backend_sched_get_n_splits(m.sched));
        }
    }
    if (reps > 0) {
        std::vector<double> v(ms.begin() + 1, ms.end()); std::sort(v.begin(), v.end());
        printf("{\"device\":\"%s\",\"B\":%d,\"T\":%lld,\"median_ms\":%.2f,\"min_ms\":%.2f}\n", argv[2], B, (long long) T, v[v.size() / 2], v[0]);
    }
    free_model(m);
    return 0;
}
#endif

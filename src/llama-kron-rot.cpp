#include "llama-kron-rot.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdlib>
#include <map>
#include <string>
#include <vector>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace {
struct kron_rot_entry {
    const void *    owner;
    llama_kron_rot t;
};
std::mutex                                                   g_mtx;
std::unordered_map<const ggml_tensor *, kron_rot_entry>          g_map;
}

void llama_kron_rot_register(const void * owner, const ggml_tensor * w, const llama_kron_rot & t) {
    std::lock_guard<std::mutex> lock(g_mtx);
    g_map[w] = { owner, t };
}

void llama_kron_rot_unregister(const void * owner) {
    std::lock_guard<std::mutex> lock(g_mtx);
    for (auto it = g_map.begin(); it != g_map.end(); ) {
        if (it->second.owner == owner) {
            it = g_map.erase(it);
        } else {
            ++it;
        }
    }
}

const llama_kron_rot * llama_kron_rot_find(const ggml_tensor * w) {
    std::lock_guard<std::mutex> lock(g_mtx);
    if (g_map.empty()) {
        return nullptr;
    }
    auto it = g_map.find(w);
    return it == g_map.end() ? nullptr : &it->second.t;   // entries do not change while the model lives
}

bool llama_kron_rot_empty() {
    std::lock_guard<std::mutex> lock(g_mtx);
    return g_map.empty();
}

bool llama_kron_rot_enabled()       { return true; }
bool llama_kron_rot_fused_op()      { return true; }
bool llama_kron_rot_shift_enabled() { return true; }

static std::string kron_rot_bytes(const ggml_tensor * t) {
    std::string b(ggml_nbytes(t), '\0');
    ggml_backend_tensor_get(t, b.data(), 0, b.size());
    return b;
}

int llama_kron_rot_dedupe(const void * owner) {
    std::lock_guard<std::mutex> lock(g_mtx);
    std::map<std::string, std::pair<ggml_tensor *, ggml_tensor *>> canon;
    std::map<const ggml_tensor *, std::string> cache;
    auto bytes_of = [&](const ggml_tensor * t) -> const std::string & {
        auto it = cache.find(t);
        if (it == cache.end()) {
            it = cache.emplace(t, kron_rot_bytes(t)).first;
        }
        return it->second;
    };
    for (auto & [w, e] : g_map) {
        if (e.owner != owner) {
            continue;
        }
        const std::string key = std::string(ggml_type_name(e.t.r1->type)) + ":" + std::to_string(e.t.r1->ne[0]) + "x" +
            std::to_string(e.t.r2->ne[0]) + ":" + bytes_of(e.t.r1) + "|" + bytes_of(e.t.r2);
        auto it = canon.find(key);
        if (it == canon.end()) {
            canon.emplace(key, std::make_pair(e.t.r1, e.t.r2));
        } else {
            e.t.r1 = it->second.first;
            e.t.r2 = it->second.second;
        }
    }
    return (int) canon.size();
}

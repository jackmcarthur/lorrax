// rtc_build.cc -- see rtc_build.h.
//
// One body for both device legs.  The vendor appears in exactly three places, each a visible
// #if on the leg: the module API table (driver_api), the RTC entry-point table (rtc_api), and
// the image test (is_image).  Everything else -- the key rule, the disk format, the compile and
// load sequence, the messages -- is shared text.
#include "rtc_build.h"
#include "mkl_thread_pin.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <ctime>
#include <deque>
#include <fstream>
#include <map>
#include <mutex>
#include <random>
#include <sstream>
#include <thread>
#include <unordered_set>

#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdlib>

#if defined(LRX_LEG_ROCM)
#  include <hip/hiprtc.h>
#  define LRX_RTC_SYM(x) hiprtc##x
#else
#  include <nvrtc.h>
#  define LRX_RTC_SYM(x) nvrtc##x
#endif

namespace lorrax_ffi::rtc {

// --------------------------------------------------------------------------------------------
// The module API
// --------------------------------------------------------------------------------------------
#if defined(LRX_LEG_ROCM)
// The HIP runtime is linked (hip::host): its module calls are the table, bound at first use.
const DriverApi& driver_api() {
    static DriverApi api = [] {
        DriverApi a;
        a.ModuleLoadData = &hipModuleLoadData;
        a.ModuleUnload = &hipModuleUnload;
        a.ModuleGetFunction = &hipModuleGetFunction;
        a.LaunchKernel = &hipModuleLaunchKernel;
        a.ok = true;
        return a;
    }();
    return api;
}

std::string err_string(Result r) {
    const char* name = hipGetErrorName(r);
    const char* text = hipGetErrorString(r);
    return std::string(name ? name : "hipError") + ": " + (text ? text : "?");
}
#else
const DriverApi& driver_api() {
    static DriverApi api = [] {
        DriverApi a;
        void* h = RTLD_DEFAULT;
        if (dlsym(h, "cuLaunchKernel") == nullptr) {
            h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
            if (h == nullptr) { a.err = "dlopen(libcuda.so.1) failed"; return a; }
        }
        auto need = [&](const char* name) {
            void* p = dlsym(h, name);
            if (p == nullptr) a.err += std::string(a.err.empty() ? "" : "; ") + "dlsym(" + name + ")";
            return p;
        };
        a.ModuleLoadData = reinterpret_cast<decltype(a.ModuleLoadData)>(need("cuModuleLoadData"));
        a.ModuleUnload = reinterpret_cast<decltype(a.ModuleUnload)>(need("cuModuleUnload"));
        a.ModuleGetFunction = reinterpret_cast<decltype(a.ModuleGetFunction)>(need("cuModuleGetFunction"));
        a.LaunchKernel = reinterpret_cast<decltype(a.LaunchKernel)>(need("cuLaunchKernel"));
        a.CtxGetCurrent = reinterpret_cast<decltype(a.CtxGetCurrent)>(need("cuCtxGetCurrent"));
        a.GetErrorString = reinterpret_cast<decltype(a.GetErrorString)>(need("cuGetErrorString"));
        a.FuncSetAttribute = reinterpret_cast<decltype(a.FuncSetAttribute)>(need("cuFuncSetAttribute"));
        a.FuncGetAttribute = reinterpret_cast<decltype(a.FuncGetAttribute)>(need("cuFuncGetAttribute"));
        a.ok = a.ModuleLoadData && a.ModuleUnload && a.ModuleGetFunction && a.LaunchKernel &&
               a.CtxGetCurrent && a.GetErrorString && a.FuncSetAttribute && a.FuncGetAttribute;
        return a;
    }();
    return api;
}

std::string err_string(CUresult r) {
    const char* text = nullptr;
    if (driver_api().GetErrorString && driver_api().GetErrorString(r, &text) == CUDA_SUCCESS && text)
        return text;
    return "CUresult=" + std::to_string(static_cast<int>(r));
}
#endif

// --------------------------------------------------------------------------------------------
// The RTC library
// --------------------------------------------------------------------------------------------
// Its entry points, one spelling per call through LRX_RTC_SYM; the image calls are the one pair
// whose names differ (a cubin on CUDA, a code object on ROCm).
struct RtcApi {
    decltype(&LRX_RTC_SYM(CreateProgram)) CreateProgram = nullptr;
    decltype(&LRX_RTC_SYM(CompileProgram)) CompileProgram = nullptr;
    decltype(&LRX_RTC_SYM(GetProgramLogSize)) GetProgramLogSize = nullptr;
    decltype(&LRX_RTC_SYM(GetProgramLog)) GetProgramLog = nullptr;
    decltype(&LRX_RTC_SYM(DestroyProgram)) DestroyProgram = nullptr;
    decltype(&LRX_RTC_SYM(GetErrorString)) GetErrorString = nullptr;
    decltype(&LRX_RTC_SYM(Version)) Version = nullptr;
#if defined(LRX_LEG_ROCM)
    decltype(&hiprtcGetCodeSize) GetImageSize = nullptr;
    decltype(&hiprtcGetCode) GetImage = nullptr;
    static constexpr const char* kGetImageSize = "hiprtcGetCodeSize";
    static constexpr const char* kGetImage = "hiprtcGetCode";
#else
    decltype(&nvrtcGetCUBINSize) GetImageSize = nullptr;
    decltype(&nvrtcGetCUBIN) GetImage = nullptr;
    static constexpr const char* kGetImageSize = "nvrtcGetCUBINSize";
    static constexpr const char* kGetImage = "nvrtcGetCUBIN";
#endif
    std::string path;                                            // the loaded library's real path
    bool ok = false;
    std::string err;
};

// The loaded library holding `sym`: its real path, whose file name carries the patch level
// (libnvrtc.so.13.2.78, libhiprtc.so.7.14.60850), which <rtc>Version's major.minor does not.
static std::string library_realpath(void* sym) {
    Dl_info info{};
    if (!dladdr(sym, &info) || !info.dli_fname) return "";
    char buf[4096];
    return realpath(info.dli_fname, buf) ? std::string(buf) : std::string(info.dli_fname);
}

#if defined(LRX_LEG_ROCM)
// hipRTC beside the HIP runtime this process mapped (the JAX plugin's): one ROCm per process.
// A copy already mapped under the soname is used as is.
static RtcApi resolve_rtc() {
    RtcApi a;
    const std::string soname = "libhiprtc.so." + std::to_string(HIP_VERSION_MAJOR);
    void* h = dlopen(soname.c_str(), RTLD_NOW | RTLD_NOLOAD);
    std::string tried = soname + " (already mapped)";
    if (h == nullptr) {
        const std::string hip = library_realpath(reinterpret_cast<void*>(&hipModuleLoadData));
        const std::string dir = hip.substr(0, hip.find_last_of('/'));
        const std::string beside = dir + "/" + soname;
        h = dlopen(beside.c_str(), RTLD_NOW | RTLD_GLOBAL);
        tried += ", " + beside + " (beside the HIP runtime " + hip + ")";
    }
    if (h == nullptr) {
        const char* why = dlerror();
        a.err = "no hipRTC: tried " + tried + (why ? std::string(": ") + why : std::string());
        return a;
    }
    auto need = [&](const char* name) {
        void* p = dlsym(h, name);
        if (p == nullptr) a.err += std::string(a.err.empty() ? "" : "; ") + "dlsym(" + name + ")";
        return p;
    };
#  define LRX_RTC_BIND(field, name) a.field = reinterpret_cast<decltype(a.field)>(need(name))
    LRX_RTC_BIND(CreateProgram, "hiprtcCreateProgram");
    LRX_RTC_BIND(CompileProgram, "hiprtcCompileProgram");
    LRX_RTC_BIND(GetProgramLogSize, "hiprtcGetProgramLogSize");
    LRX_RTC_BIND(GetProgramLog, "hiprtcGetProgramLog");
    LRX_RTC_BIND(DestroyProgram, "hiprtcDestroyProgram");
    LRX_RTC_BIND(GetErrorString, "hiprtcGetErrorString");
    LRX_RTC_BIND(Version, "hiprtcVersion");
    LRX_RTC_BIND(GetImageSize, "hiprtcGetCodeSize");
    LRX_RTC_BIND(GetImage, "hiprtcGetCode");
#  undef LRX_RTC_BIND
    a.ok = a.err.empty();
    if (a.ok) a.path = library_realpath(reinterpret_cast<void*>(a.Version));
    return a;
}
#else
// NVRTC is linked: the table is its entry points.
static RtcApi resolve_rtc() {
    RtcApi a;
    a.CreateProgram = &nvrtcCreateProgram;
    a.CompileProgram = &nvrtcCompileProgram;
    a.GetProgramLogSize = &nvrtcGetProgramLogSize;
    a.GetProgramLog = &nvrtcGetProgramLog;
    a.DestroyProgram = &nvrtcDestroyProgram;
    a.GetErrorString = &nvrtcGetErrorString;
    a.Version = &nvrtcVersion;
    a.GetImageSize = &nvrtcGetCUBINSize;
    a.GetImage = &nvrtcGetCUBIN;
    a.path = library_realpath(reinterpret_cast<void*>(&nvrtcVersion));
    a.ok = true;
    return a;
}
#endif

static const RtcApi& rtc_api() {
    static const RtcApi api = resolve_rtc();
    return api;
}

uint64_t fnv1a(std::string_view data, uint64_t h) {
    for (unsigned char c : data) { h ^= c; h *= 1099511628211ULL; }
    return h;
}

std::string hex16(uint64_t v) {
    char b[17]; std::snprintf(b, sizeof b, "%016llx", static_cast<unsigned long long>(v)); return b;
}

bool exists(const std::string& p) { struct stat st; return stat(p.c_str(), &st) == 0; }

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    std::ostringstream os; os << f.rdbuf();
    return os.str();
}

std::string arch_option(const std::string& arch) {
#if defined(LRX_LEG_ROCM)
    return "--offload-arch=" + arch;
#else
    return "--gpu-architecture=" + arch;
#endif
}

std::string arch_tag(const std::string& arch) {
    std::string t = arch.substr(0, arch.find(':'));
    t.erase(std::remove(t.begin(), t.end(), '_'), t.end());
    return t;
}

static bool make_dirs(const std::string& dir);

static std::string node_meta_dir() {
    static const std::string dir = [] {
        const char* user = std::getenv("USER");
        return "/tmp/lorrax-" + (user && *user ? std::string(user) : std::to_string(getuid())) + "/rtc-meta";
    }();
    return dir;
}

static std::string stat_token(const std::string& p) {
    struct stat st{};
    if (stat(p.c_str(), &st) != 0) return "";
    std::ostringstream os;
    os << static_cast<long long>(st.st_dev) << ":" << static_cast<long long>(st.st_ino) << ":"
       << static_cast<long long>(st.st_mtime) << ":" << static_cast<long long>(st.st_size);
    return os.str();
}

static bool node_meta_load(const std::string& tag, const std::string& key_str,
                           const std::string& expect_tok, std::string* out) {
    if (expect_tok.empty()) return false;
    const std::string path = node_meta_dir() + "/" + tag + "_" + hex16(fnv1a(key_str)) + ".meta";
    const std::string blob = read_file(path);
    const size_t nl = blob.find('\n');
    if (nl == std::string::npos) return false;
    const std::string hdr = blob.substr(0, nl);
    static constexpr std::string_view kPrefix = "LRXMETA1 ";
    if (hdr.size() <= kPrefix.size() + 17 || hdr.compare(0, kPrefix.size(), kPrefix) != 0) return false;
    const size_t sp = hdr.rfind(' ');
    if (sp == std::string::npos || sp <= kPrefix.size()) return false;
    const std::string tok = hdr.substr(kPrefix.size(), sp - kPrefix.size());
    const std::string sig = hdr.substr(sp + 1);
    if (tok != expect_tok || sig.size() != 16) return false;
    const std::string payload = blob.substr(nl + 1);
    if (hex16(fnv1a(payload)) != sig) return false;
    *out = payload;
    return true;
}

static void node_meta_store(const std::string& tag, const std::string& key_str,
                            const std::string& tok, const std::string& payload) {
    if (tok.empty()) return;
    const std::string dir = node_meta_dir();
    if (!make_dirs(dir)) return;
    const std::string path = dir + "/" + tag + "_" + hex16(fnv1a(key_str)) + ".meta";
    std::random_device rd;
    const std::string tmp = path + ".tmp." + std::to_string(getpid()) + "." +
                            hex16(rd() ^ (uint64_t(rd()) << 32));
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return;
        f << "LRXMETA1 " << tok << ' ' << hex16(fnv1a(payload)) << '\n';
        f.write(payload.data(), static_cast<std::streamsize>(payload.size()));
        if (!f.good()) { f.close(); unlink(tmp.c_str()); return; }
    }
    if (rename(tmp.c_str(), path.c_str()) != 0) unlink(tmp.c_str());
}

// Cache non-empty immutable toolchain version header contents per path (in-process + stat-validated
// node-local /tmp stamp) so warm cubin lookups and peer ranks do not repeatedly open CFS files.
static std::string read_version_file_cached(const std::string& path) {
    static std::mutex mu;
    static std::map<std::string, std::string> cache;
    {
        std::lock_guard<std::mutex> lock(mu);
        auto it = cache.find(path);
        if (it != cache.end()) return it->second;
    }
    const std::string tok = stat_token(path);
    std::string text;
    if (!node_meta_load("ver", path, tok, &text)) {
        text = read_file(path);
        if (!text.empty()) node_meta_store("ver", path, tok, text);
    }
    if (!text.empty()) {
        std::lock_guard<std::mutex> lock(mu);
        cache.emplace(path, text);
    }
    return text;
}

#if defined(LRX_LEG_CUDA)
// The CUDA toolkit include next to the loaded libnvrtc (lib64 or targets/<arch>/lib); cached in-process.
std::string toolkit_include(std::string* why) {
    static std::mutex mu;
    static bool resolved = false;
    static std::string cached_inc, cached_why;
    std::lock_guard<std::mutex> lock(mu);
    if (resolved) {
        if (cached_inc.empty() && why) *why = cached_why;
        return cached_inc;
    }
    Dl_info info{};
    if (!dladdr(reinterpret_cast<void*>(&nvrtcVersion), &info) || !info.dli_fname) {
        cached_why = "dladdr(nvrtcVersion) found no library path";
        resolved = true;
        if (why) *why = cached_why;
        return "";
    }
    std::string lib(info.dli_fname);
    lib = lib.substr(0, lib.find_last_of('/'));
    for (const char* rel : {"/../include", "/../../include"}) {
        const std::string inc = lib + rel;
        if (exists(inc + "/cccl/cuda/std/type_traits") || exists(inc + "/cuda/std/type_traits")) {
            cached_inc = inc;
            resolved = true;
            return cached_inc;
        }
    }
    cached_why = "no include/cccl/cuda/std/type_traits beside the loaded libnvrtc (" + lib + ")";
    resolved = true;
    if (why) *why = cached_why;
    return "";
}

// The nvidia-mathdx wheel's dist-info directory name(s) beside `root`
// (<site>/nvidia/mathdx -> <site>/nvidia_mathdx-<version>.dist-info): cached in-process and via a
// stat-validated node-local /tmp stamp so peer ranks and repeated runs skip CFS site-packages scans.
static std::string mathdx_dist_info(const std::string& root) {
    static std::mutex mu;
    static std::map<std::string, std::string> cache;
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(root);
    if (it != cache.end()) return it->second;
    const std::string site = root + "/../..";
    const std::string tok = stat_token(site);
    std::string out;
    if (!node_meta_load("mathdx", root, tok, &out)) {
        DIR* d = opendir(site.c_str());
        if (!d) return "";
        std::vector<std::string> names;
        while (dirent* e = readdir(d)) {
            const std::string n(e->d_name);
            if (n.rfind("nvidia_mathdx-", 0) == 0 && n.size() > 10 && n.substr(n.size() - 10) == ".dist-info")
                names.push_back(n);
        }
        closedir(d);
        std::sort(names.begin(), names.end());
        for (const auto& n : names) out += n + ";";
        node_meta_store("mathdx", root, tok, out);
    }
    cache.emplace(root, out);
    return out;
}

// The node-local copy of the header trees that ffi.fft.stage_nvrtc_headers makes,
// /tmp/lorrax-<USER or uid>/nvrtc-include/<16 hex>, when its .complete marker exists;
// else "".  The hex is FNV-1a over (basename + "\x1e" + content) of the cuFFTDx,
// commonDx, CUTLASS and CCCL version files, then "mathdx-dist:" + the wheel's
// dist-info names -- the toolchain the image key already hashes; ffi/fft.py
// _nvrtc_stage_key computes the same.  The path is computed once per header root and
// the marker is checked on every call, so a copy that lands mid-run is used from then on.
static std::string node_header_stage_path(const std::string& root, const std::string& cuda_inc,
                                          const std::string& cccl) {
    static std::mutex mu;
    static std::map<std::string, std::string> paths;
    std::lock_guard<std::mutex> lock(mu);
    auto it = paths.find(root + "|" + cuda_inc);
    if (it == paths.end()) {
        const std::string inc = root + "/include";
        uint64_t h = fnv1a("");
        for (const std::string& f : {inc + "/cufftdx/cufftdx_version.hpp", inc + "/commondx/commondx_version.hpp",
                                     root + "/external/cutlass/include/cutlass/version.h", cccl})
            h = fnv1a(f.substr(f.find_last_of('/') + 1) + "\x1e" + read_version_file_cached(f), h);
        h = fnv1a("mathdx-dist:" + mathdx_dist_info(root), h);
        const char* user = std::getenv("USER");
        it = paths.emplace(root + "|" + cuda_inc,
                           "/tmp/lorrax-" + (user && *user ? std::string(user) : std::to_string(getuid())) +
                               "/nvrtc-include/" + hex16(h)).first;
    }
    return it->second;
}

static std::vector<std::string> staged_mathdx_includes(const std::string& stage, bool no_cutlass) {
    if (no_cutlass)
        return {stage + "/nvidia/mathdx/include", stage + "/cuda_include/cccl", stage + "/cuda_include"};
    return {stage + "/nvidia/mathdx/include", stage + "/nvidia/mathdx/external/cutlass/include",
            stage + "/cuda_include/cccl", stage + "/cuda_include"};
}

static bool header_stage_ready(const std::string& stage, bool no_cutlass) {
    return exists(stage + "/.complete") || (no_cutlass && exists(stage + "/.complete_cufftdx"));
}

// On a cold NVRTC miss only, if ffi.fft.stage_nvrtc_headers() is actively copying headers to /tmp
// right now (holding flock on stage + ".lock"), wait briefly so NVRTC reads /tmp instead of CFS/DVS.
static bool await_header_stage(const std::string& stage, bool no_cutlass) {
    if (stage.empty()) return false;
    if (header_stage_ready(stage, no_cutlass)) return true;
    const std::string lock_path = stage + ".lock";
    if (!exists(lock_path)) return false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (!header_stage_ready(stage, no_cutlass) && std::chrono::steady_clock::now() < deadline) {
        const int fd = open(lock_path.c_str(), O_RDONLY);
        if (fd < 0) break;
        const int fl = flock(fd, LOCK_EX | LOCK_NB);
        if (fl == 0) {
            flock(fd, LOCK_UN);
            close(fd);
            break;  // staging finished or failed; don't wait
        }
        close(fd);
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    return header_stage_ready(stage, no_cutlass);
}

static std::string cccl_version_file(const std::string& cuda_inc) {
    static std::mutex mu;
    static std::map<std::string, std::string> cache;
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(cuda_inc);
    if (it != cache.end()) return it->second;
    const std::string nested = cuda_inc + "/cccl/cuda/std/__cccl/version.h";
    const std::string resolved = exists(nested) ? nested : cuda_inc + "/cuda/std/__cccl/version.h";
    cache.emplace(cuda_inc, resolved);
    return resolved;
}

void mathdx_toolchain(const std::string& root, const std::string& cuda_inc, const char* dx,
                      Program* p) {
    const std::string inc = root + "/include", cutlass = root + "/external/cutlass/include";
    const std::string cccl = cccl_version_file(cuda_inc);
    const bool no_cutlass = std::string_view(dx) == "cufftdx" &&
        std::find(p->defs.begin(), p->defs.end(), "-DCUFFTDX_DISABLE_CUTLASS_DEPENDENCY") != p->defs.end();
    // NVRTC opens ~2900 headers per build through these -I paths; a node-local copy of the same
    // bytes serves them when present.  Put cuda_inc/cccl before cuda_inc so <cuda/std/...> hits
    // without searching cuda_inc first.  Include paths are not keyed and version files stay the
    // wheel's, so the image key is unchanged.
    const std::string stage = node_header_stage_path(root, cuda_inc, cccl);
    p->header_stage_no_cutlass = no_cutlass;
    if (header_stage_ready(stage, no_cutlass)) {
        p->includes = staged_mathdx_includes(stage, no_cutlass);
    } else {
        if (no_cutlass) p->includes = {inc, cuda_inc + "/cccl", cuda_inc};
        else p->includes = {inc, cutlass, cuda_inc + "/cccl", cuda_inc};
        p->header_stage_dir = stage;
    }
    p->version_files = {inc + "/" + dx + "/" + dx + "_version.hpp", inc + "/commondx/commondx_version.hpp",
                        cutlass + "/cutlass/version.h", cccl};
    p->extra_key = "mathdx-dist:" + mathdx_dist_info(root);
}
#endif

// The RTC library as a key component, without its install location: the real file's name
// (a toolkit's libnvrtc.so.13.2.78 or libhiprtc.so.7.14.60850 carries the patch level), its
// size, and for a pip wheel (<site>/nvidia/cu13/lib/libnvrtc.so.13, whose name does not) the
// wheel's dist-info name (<site>/nvidia_cuda_nvrtc-13.4.92.dist-info): one listing of one
// directory.  So one image serves every install of one toolchain, and a cache or store built
// from one checkout is a hit from any other.
static std::string rtc_identity(const std::string& path) {
    static std::mutex mu;
    static std::map<std::string, std::string> cache;
    std::lock_guard<std::mutex> lock(mu);
    if (auto it = cache.find(path); it != cache.end()) return it->second;
    const size_t slash = path.find_last_of('/');
    const std::string lib_tok = stat_token(path);
    const std::string site = (slash == std::string::npos) ? std::string() : (path.substr(0, slash) + "/../../..");
    const std::string site_tok = site.empty() ? std::string("nosite") : stat_token(site);
    const std::string meta_tok = (!lib_tok.empty() && !site_tok.empty()) ? (lib_tok + "|" + site_tok) : std::string();
    std::string id;
    if (!node_meta_load("rtcid", path, meta_tok, &id)) {
        id = slash == std::string::npos ? path : path.substr(slash + 1);
        struct stat st;
        if (stat(path.c_str(), &st) == 0) id += "#" + std::to_string(static_cast<long long>(st.st_size));
        if (slash != std::string::npos) {
            if (DIR* d = opendir(site.c_str())) {
                std::vector<std::string> names;
                while (dirent* e = readdir(d)) {
                    const std::string n(e->d_name);
                    if ((n.rfind("nvidia_cuda_nvrtc", 0) == 0 || n.rfind("hiprtc", 0) == 0) &&
                        n.size() > 10 && n.substr(n.size() - 10) == ".dist-info")
                        names.push_back(n);
                }
                closedir(d);
                std::sort(names.begin(), names.end());
                for (const auto& n : names) id += ";" + n;
            }
        }
        node_meta_store("rtcid", path, meta_tok, id);
    }
    cache.emplace(path, id);
    return id;
}

uint64_t key(const Program& p, std::string* missing) {
    const RtcApi& rtc = rtc_api();
    int rtc_major = 0, rtc_minor = 0;
    if (rtc.ok) rtc.Version(&rtc_major, &rtc_minor);
    uint64_t h = fnv1a(p.src);
    for (const auto& hd : p.headers) h = fnv1a(hd.second, fnv1a("\x1d", h));
    for (const auto& d : p.defs) h = fnv1a(d, fnv1a("\x1f", h));
    for (const std::string& f : p.version_files) {
        const std::string text = read_version_file_cached(f);
        if (text.empty() && missing) *missing += (missing->empty() ? "" : ", ") + f;
        h = fnv1a(text, fnv1a("\x1e" + f.substr(f.find_last_of('/') + 1), h));
    }
    static const std::string rtc_id = rtc_identity(rtc.path);
    h = fnv1a(LRX_RTC_API + std::to_string(rtc_major) + "." + std::to_string(rtc_minor) + "@" +
              rtc_id, h);
    return fnv1a(p.extra_key, h);
}

// A cubin is an ELF image; an AMDGPU code object is an ELF image or (multi-target builds) a
// clang offload bundle.  Anything else on disk is not one of ours.
static bool is_elf(const std::vector<char>& b) {
    return b.size() > 4 && b[0] == 0x7f && b[1] == 'E' && b[2] == 'L' && b[3] == 'F';
}
static bool is_image(const std::vector<char>& b) {
#if defined(LRX_LEG_ROCM)
    static constexpr std::string_view kBundle = "__CLANG_OFFLOAD_BUNDLE__";
    return is_elf(b) || (b.size() > kBundle.size() &&
                         std::string_view(b.data(), kBundle.size()) == kBundle);
#else
    return is_elf(b);
#endif
}

// mkdir -p; true when the directory exists afterwards.
// Checks stat() before mkdir() at both the target and each prefix so read-only
// or DVS parent mounts returning EROFS/EACCES on mkdir() do not fail.
static bool make_dirs(const std::string& dir) {
    if (dir.empty()) return false;
    struct stat st{};
    if (stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) return true;
    std::string cur;
    std::stringstream ss(dir);
    std::string part;
    if (dir[0] == '/') cur = "/";
    while (std::getline(ss, part, '/')) {
        if (part.empty()) continue;
        cur += part + "/";
        struct stat pst{};
        if (stat(cur.c_str(), &pst) == 0 && S_ISDIR(pst.st_mode)) continue;
        if (mkdir(cur.c_str(), 0775) != 0 && errno != EEXIST) return false;
    }
    return stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

static constexpr std::string_view kMagic = "LRXKCONV1\n";

static bool disk_load(const std::string& path, const std::string& key_hex, std::vector<char>* image) {
    const std::string blob = read_file(path);
    const size_t head = kMagic.size() + 33;
    if (blob.size() <= head || blob.compare(0, kMagic.size(), kMagic) != 0) return false;
    if (blob.compare(kMagic.size(), 16, key_hex) != 0) return false;
    const std::string_view payload(blob.data() + head, blob.size() - head);
    if (blob.compare(kMagic.size() + 16, 16, hex16(fnv1a(payload))) != 0) return false;
    image->assign(payload.begin(), payload.end());
    return true;
}

// Unique temporary + rename: concurrent ranks each publish a whole file.
static bool disk_store(const std::string& dir, const std::string& path, const std::string& key_hex,
                       const std::vector<char>& image) {
    if (!make_dirs(dir)) return false;
    std::random_device rd;
    const std::string tmp = path + ".tmp." + std::to_string(getpid()) + "." + hex16(rd() ^ (uint64_t(rd()) << 32));
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        const std::string_view payload(image.data(), image.size());
        f.write(kMagic.data(), kMagic.size());
        f << key_hex << hex16(fnv1a(payload)) << '\n';
        f.write(image.data(), static_cast<std::streamsize>(image.size()));
        if (!f.good()) { f.close(); unlink(tmp.c_str()); return false; }
    }
    if (rename(tmp.c_str(), path.c_str()) != 0) { unlink(tmp.c_str()); return false; }
    return true;
}

static bool compile(const Program& p, std::vector<char>* image, std::string* where, std::string* err) {
    const RtcApi& rtc = rtc_api();
    if (!rtc.ok) { *where = LRX_RTC_API " resolve"; *err = rtc.err; return false; }
#if defined(LRX_LEG_ROCM)
    // Serialize in-process hipRTC/libamd_comgr compiles across background prewarm threads;
    // cross-rank parallelism uses separate OS processes so multi-rank prewarm stays fully parallel.
    static std::mutex rocm_rtc_mu;
    std::lock_guard<std::mutex> rocm_lk(rocm_rtc_mu);
#endif
    std::vector<std::string> o = p.defs;
    for (const auto& inc : p.includes) o.push_back("-I" + inc);
    std::vector<const char*> opts;
    for (auto& x : o) opts.push_back(x.c_str());
    std::vector<const char*> hdr_src, hdr_name;
    for (const auto& hd : p.headers) { hdr_name.push_back(hd.first); hdr_src.push_back(hd.second); }
    LRX_RTC_SYM(Program) prog = nullptr;
    auto nr = rtc.CreateProgram(&prog, p.src, p.name, static_cast<int>(hdr_src.size()),
                                hdr_src.empty() ? nullptr : hdr_src.data(),
                                hdr_name.empty() ? nullptr : hdr_name.data());
    constexpr auto kRtcOk = static_cast<decltype(nr)>(0);        // NVRTC_SUCCESS == HIPRTC_SUCCESS == 0
    if (nr != kRtcOk) { *where = LRX_RTC_API "CreateProgram"; *err = rtc.GetErrorString(nr); return false; }
    nr = rtc.CompileProgram(prog, static_cast<int>(opts.size()), opts.data());
    if (nr != kRtcOk) {
        size_t n = 0; std::string log;
        if (rtc.GetProgramLogSize(prog, &n) == kRtcOk && n > 1) { log.resize(n); rtc.GetProgramLog(prog, &log[0]); }
        rtc.DestroyProgram(&prog);
        *where = LRX_RTC_API "CompileProgram";
        *err = std::string(rtc.GetErrorString(nr)) + " -- " + log.substr(0, 4000);
        return false;
    }
    size_t n = 0;
    if (rtc.GetImageSize(prog, &n) != kRtcOk || n == 0) {
        rtc.DestroyProgram(&prog); *where = RtcApi::kGetImageSize; *err = "empty cubin"; return false;
    }
    image->assign(n, 0);
    nr = rtc.GetImage(prog, image->data());
    rtc.DestroyProgram(&prog);
    if (nr != kRtcOk || !is_image(*image)) {
        *where = RtcApi::kGetImage;
        *err = nr != kRtcOk ? rtc.GetErrorString(nr) : "image is not an ELF cubin";
        return false;
    }
    return true;
}

static std::string host_name() {
    // Store in POD buffer (trivial destruction) so background workers can never
    // observe a destroyed std::string static during process shutdown.
    static std::once_flag once;
    static char buf[256] = {};
    std::call_once(once, [] {
        if (gethostname(buf, sizeof(buf) - 1) != 0 || buf[0] == '\0') {
            std::snprintf(buf, sizeof(buf), "unknown");
        } else {
            buf[sizeof(buf) - 1] = '\0';
        }
    });
    return std::string(buf);
}

static void unlink_if_inode_matches(const std::string& path, dev_t dev, ino_t ino) {
    struct stat cur{};
    if (lstat(path.c_str(), &cur) == 0 && cur.st_dev == dev && cur.st_ino == ino) {
        (void)unlink(path.c_str());
    }
}

// True when `lock_path` belongs to a dead local process (with a complete trailing
// newline tag and age >= 2 s so newly created locks are never misclassified) or
// is older than 180 s (stale lock).  Records the stat (dev, ino) so callers only
// unlink if the same lock inode is still present.
static bool lock_is_stale(const std::string& lock_path, dev_t* dev_out = nullptr,
                          ino_t* ino_out = nullptr) {
    struct stat st{};
    if (lstat(lock_path.c_str(), &st) != 0) return false;
    if (dev_out) *dev_out = st.st_dev;
    if (ino_out) *ino_out = st.st_ino;
    const std::time_t age = std::time(nullptr) - st.st_mtime;
    if (age > 180) return true;
    if (age < 2) return false;
    const std::string body = read_file(lock_path);
    const size_t nl = body.find('\n');
    if (nl == std::string::npos) return false;
    const size_t colon = body.find(':');
    if (colon == std::string::npos || colon >= nl ||
        body.compare(0, colon, host_name()) != 0) return false;
    char* end = nullptr;
    const long pid = std::strtol(body.c_str() + colon + 1, &end, 10);
    return end == body.c_str() + nl && pid > 0 &&
           kill(static_cast<pid_t>(pid), 0) == -1 && errno == ESRCH;
}

struct LockFile {
    std::string path;
    bool held = false;
    bool has_inode = false;
    dev_t dev = 0;
    ino_t ino = 0;
    void record_inode(int fd) {
        struct stat st{};
        if (fstat(fd, &st) == 0) {
            dev = st.st_dev;
            ino = st.st_ino;
            has_inode = true;
        }
    }
    ~LockFile() {
        if (!held) return;
        if (has_inode) {
            unlink_if_inode_matches(path, dev, ino);
        } else {
            (void)unlink(path.c_str());
        }
    }
};

static bool compile_with_stage(const Program& p, std::vector<char>* image, std::string* where, std::string* err) {
#if defined(LRX_LEG_CUDA)
    if (!p.header_stage_dir.empty() && await_header_stage(p.header_stage_dir, p.header_stage_no_cutlass)) {
        Program staged = p;
        staged.includes = staged_mathdx_includes(p.header_stage_dir, p.header_stage_no_cutlass);
        return compile(staged, image, where, err);
    }
#endif
    return compile(p, image, where, err);
}

bool try_precompile(const Program& p, const std::string& cache_dir, const std::string& cache_path,
                    const std::string& key_hex) {
    if (cache_path.empty() || cache_dir.empty() || exists(cache_path)) return false;
    if (!make_dirs(cache_dir)) return false;
    LockFile lf{cache_path + ".lock", false};
    const int fd = open(lf.path.c_str(), O_CREAT | O_EXCL | O_WRONLY, 0664);
    if (fd < 0) {
        dev_t sdev = 0;
        ino_t sino = 0;
        if (errno == EEXIST && lock_is_stale(lf.path, &sdev, &sino)) {
            unlink_if_inode_matches(lf.path, sdev, sino);
        }
        return false;
    }
    lf.held = true;
    lf.record_inode(fd);
    const std::string tag = host_name() + ":" + std::to_string(getpid()) + "\n";
    if (write(fd, tag.data(), tag.size()) < 0) {}
    close(fd);
    if (exists(cache_path)) return false;
    std::vector<char> image;
    std::string where, err;
    if (!compile_with_stage(p, &image, &where, &err)) return false;
    return disk_store(cache_dir, cache_path, key_hex, image);
}

namespace {
class PrewarmPool {
  public:
    PrewarmPool() {
        // Eagerly initialize all function-local statics touched by background
        // worker threads BEFORE PrewarmPool completes construction so C++
        // reverse-order static destruction always runs ~PrewarmPool() (and joins
        // workers) BEFORE any of these statics are destroyed.
        (void)host_name();
        (void)rtc_api();
        (void)node_meta_dir();
        (void)read_version_file_cached("");
    }
    static PrewarmPool& instance() {
        static PrewarmPool pool;
        return pool;
    }
    void enqueue(PrewarmTask task, bool urgent = false) {
        if (task.path.empty() || task.dir.empty() || exists(task.path)) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_ || !seen_.insert(task.path).second) return;
        if (workers_.empty()) {
            const unsigned hw = std::thread::hardware_concurrency();
            const int n_workers = static_cast<int>(std::clamp(hw / 4u, 2u, 4u));
            for (int i = 0; i < n_workers; ++i) workers_.emplace_back([this] { run(); });
        }
        if (urgent) queue_.push_front(std::move(task));
        else queue_.push_back(std::move(task));
        cv_.notify_one();
    }
    void drain() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this] { return queue_.empty() && active_ == 0; });
    }
    ~PrewarmPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            queue_.clear();
        }
        cv_.notify_all();
        for (auto& w : workers_) if (w.joinable()) w.join();
    }
  private:
    void run() {
        while (true) {
            PrewarmTask task;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this] { return stop_ || !queue_.empty(); });
                if (stop_) return;
                task = std::move(queue_.front());
                queue_.pop_front();
                ++active_;
            }
            try_precompile(task.prog, task.dir, task.path, task.key_hex);
            {
                std::lock_guard<std::mutex> lk(mu_);
                --active_;
                if (queue_.empty() && active_ == 0) cv_done_.notify_all();
            }
        }
    }
    std::mutex mu_;
    std::condition_variable cv_, cv_done_;
    std::deque<PrewarmTask> queue_;
    std::unordered_set<std::string> seen_;
    std::vector<std::thread> workers_;
    int active_ = 0;
    bool stop_ = false;
};
}  // namespace

void prewarm_enqueue(PrewarmTask task, bool urgent) {
    PrewarmPool::instance().enqueue(std::move(task), urgent);
}

void prewarm_drain() {
    PrewarmPool::instance().drain();
}

static bool is_transient_module_load_error(Result cr) {
#if defined(LRX_LEG_ROCM)
    return cr == hipErrorOutOfMemory || cr == hipErrorInvalidContext ||
           cr == hipErrorNotInitialized || cr == hipErrorDeinitialized;
#else
    return cr == CUDA_ERROR_OUT_OF_MEMORY || cr == CUDA_ERROR_INVALID_CONTEXT ||
           cr == CUDA_ERROR_NOT_INITIALIZED || cr == CUDA_ERROR_DEINITIALIZED ||
           cr == CUDA_ERROR_CONTEXT_IS_DESTROYED;
#endif
}

bool build(const Program& p, const std::string& cache_dir, const std::string& cache_path,
           const std::string& key_hex, Image* out, std::string* where, std::string* err) {
    const DriverApi& api = driver_api();
    if (!api.ok) { *where = "driver-api resolve"; *err = api.err; return false; }
    using Clock = std::chrono::steady_clock;
    auto ms_between = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto t0 = Clock::now();
    std::vector<char> image;
    double lock_wait_ms = 0.0;
    double disk_load_ms = 0.0;
    bool waited_for_peer = false;
    // A disk image must frame, hash AND be an image; one the module loader then refuses
    // is deleted and rebuilt once below.
    bool from_disk = !cache_path.empty() && disk_load(cache_path, key_hex, &image) && is_image(image);
    if (from_disk) {
        disk_load_ms = ms_between(t0, Clock::now());
    }
    bool stored = false, rebuilt_bad = false;
    if (!from_disk) {
        // Coordinate cold builds across ranks sharing cache_path: one rank claims cache_path.lock
        // atomically (O_CREAT|O_EXCL), compiles once and publishes via atomic rename; peer ranks
        // wait briefly and load the published cubin instead of running redundant concurrent builds.
        LockFile lf{cache_path + ".lock", false};
        if (!cache_path.empty() && make_dirs(cache_dir)) {
            const auto t_lock0 = Clock::now();
            const auto deadline = t_lock0 + std::chrono::seconds(120);
            // Jittered exponential backoff (25 -> 50 -> 100 -> 250 -> 500 -> 1000 ms, plus
            // deterministic per-rank/PID/host jitter in [0, base_ms / 2]) prevents 4096 cold
            // ranks from hammering Lustre MDT with 163,800 stat/open RPCs/sec.
            static constexpr int kBackoffMs[] = {25, 50, 100, 250, 500, 1000};
            static constexpr int kBackoffSteps = static_cast<int>(sizeof(kBackoffMs) / sizeof(kBackoffMs[0]));
            uint64_t jitter_state = fnv1a(
                cache_path,
                static_cast<uint64_t>(getpid()) * 2654435761ULL ^ fnv1a(host_name()));
            if (jitter_state == 0) jitter_state = 0x9e3779b97f4a7c15ULL;
            int backoff_idx = 0;
            while (!from_disk) {
                const int fd = open(lf.path.c_str(), O_CREAT | O_EXCL | O_WRONLY, 0664);
                if (fd >= 0) {
                    lf.held = true;
                    lf.record_inode(fd);
                    const std::string tag = host_name() + ":" + std::to_string(getpid()) + "\n";
                    if (write(fd, tag.data(), tag.size()) < 0) {}
                    close(fd);
                    const auto t_dl = Clock::now();
                    from_disk = disk_load(cache_path, key_hex, &image) && is_image(image);
                    if (from_disk) {
                        const auto t_dl_end = Clock::now();
                        disk_load_ms = ms_between(t_dl, t_dl_end);
                        if (waited_for_peer) lock_wait_ms = ms_between(t_lock0, t_dl);
                    }
                    break;
                }
                if (errno != EEXIST) break;
                waited_for_peer = true;
                const auto t_dl = Clock::now();
                if (disk_load(cache_path, key_hex, &image) && is_image(image)) {
                    const auto t_dl_end = Clock::now();
                    from_disk = true;
                    disk_load_ms = ms_between(t_dl, t_dl_end);
                    lock_wait_ms = ms_between(t_lock0, t_dl);
                    break;
                }
                dev_t sdev = 0;
                ino_t sino = 0;
                if (lock_is_stale(lf.path, &sdev, &sino)) {
                    unlink_if_inode_matches(lf.path, sdev, sino);
                    continue;
                }
                const auto now = Clock::now();
                if (now >= deadline) {
                    lock_wait_ms = ms_between(t_lock0, now);
                    break;
                }
                const int base_ms = kBackoffMs[std::min(backoff_idx, kBackoffSteps - 1)];
                if (backoff_idx + 1 < kBackoffSteps) ++backoff_idx;
                jitter_state ^= jitter_state >> 12;
                jitter_state ^= jitter_state << 25;
                jitter_state ^= jitter_state >> 27;
                const uint64_t jval = jitter_state * 2685821657736338717ULL;
                const int jitter_ms = static_cast<int>(jval % static_cast<uint64_t>(base_ms / 2 + 1));
                const auto remain = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
                const auto sleep_ms = std::min<std::chrono::milliseconds>(
                    std::chrono::milliseconds(base_ms + jitter_ms),
                    std::max(std::chrono::milliseconds(1), remain));
                std::this_thread::sleep_for(sleep_ms);
            }
        }
        if (!from_disk) {
            if (!compile_with_stage(p, &image, where, err)) return false;
            if (!cache_path.empty()) stored = disk_store(cache_dir, cache_path, key_hex, image);
        }
    }
    const auto t_mod0 = Clock::now();
    Module module = nullptr;
    Result cr = api.ModuleLoadData(&module, image.data());
    if (cr != kOk && from_disk && !is_transient_module_load_error(cr)) {
        unlink(cache_path.c_str());
        from_disk = false; rebuilt_bad = true; disk_load_ms = 0.0;
        if (!compile_with_stage(p, &image, where, err)) return false;
        stored = disk_store(cache_dir, cache_path, key_hex, image);
        cr = api.ModuleLoadData(&module, image.data());
    }
    if (cr != kOk) { *where = LRX_MODULE_API "ModuleLoadData"; *err = err_string(cr); return false; }
    cr = api.ModuleGetFunction(&out->fn, module, p.kernel);
    out->fns.assign(p.entries.size(), nullptr);
    for (size_t i = 0; i < p.entries.size() && cr == kOk; ++i)
        cr = api.ModuleGetFunction(&out->fns[i], module, p.entries[i]);
    if (cr != kOk) {
        if (module != nullptr && api.ModuleUnload != nullptr) (void)api.ModuleUnload(module);
        out->mod = nullptr;
        out->fn = nullptr;
        out->fns.clear();
        *where = LRX_MODULE_API "ModuleGetFunction";
        *err = err_string(cr);
        return false;
    }
    out->mod = module;
    const auto t_end = Clock::now();
    const double total_ms = ms_between(t0, t_end);
    if (from_disk) {
        disk_load_ms += ms_between(t_mod0, t_end);
    }
    out->lock_wait_ms = lock_wait_ms;
    out->disk_load_ms = disk_load_ms;
    // Report truthful disk_load_ms (excluding peer .lock wait) on disk hits so callers
    // never log a misleading "disk-cache hit ... in 15300 ms" after waiting on a peer rank.
    out->ms = (from_disk && waited_for_peer) ? disk_load_ms : total_ms;
    out->from_disk = from_disk;
    out->stored = stored;
    out->rebuilt_bad = rebuilt_bad;
    if (waited_for_peer && from_disk && lock_wait_ms >= 1.0 &&
        (mklpin::announce_here() || mklpin::debug_print_here())) {
        std::fprintf(stderr,
            "[rtc_build] %s peer .lock wait %.1f ms, disk load %.1f ms (total %.1f ms, %s)\n",
            p.kernel ? p.kernel : "kernel", lock_wait_ms, disk_load_ms, total_ms,
            cache_path.c_str());
    }
    return true;
}

}  // namespace lorrax_ffi::rtc

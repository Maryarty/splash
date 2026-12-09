#include "model/WeightImages.hpp"

#include "model/Bfloat16.hpp"

#include <dispatch/dispatch.h>

#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace splash::model {

namespace {

constexpr size_t kWriteChunkBytes = 64u * 1024u * 1024u;

struct MmapMapping {
  void *addr = nullptr;
  uint64_t bytes = 0;

  MmapMapping() = default;
  MmapMapping(const MmapMapping &) = delete;
  MmapMapping &operator=(const MmapMapping &) = delete;
  ~MmapMapping() {
    if (addr && addr != MAP_FAILED) ::munmap(addr, static_cast<size_t>(bytes));
  }
};

std::optional<std::filesystem::path> mmapWeightCacheDir() {
  const char *env = std::getenv("SPLASH_MMAP_WEIGHT_CACHE");
  if (!env || env[0] == '\0') return std::nullopt;
  std::string raw(env);
  std::string lower;
  lower.reserve(raw.size());
  for (const unsigned char ch : raw) lower.push_back(static_cast<char>(std::tolower(ch)));
  if (lower == "0" || lower == "off" || lower == "false") return std::nullopt;
  if (lower == "1" || lower == "on" || lower == "true") {
    if (const char *home = std::getenv("HOME"); home && home[0] != '\0') {
      return std::filesystem::path(home) / "Library/Caches/splash/weight-images";
    }
    if (const char *tmpdir = std::getenv("TMPDIR"); tmpdir && tmpdir[0] != '\0') {
      return std::filesystem::path(tmpdir) / "splash-weight-images";
    }
    return std::filesystem::temp_directory_path() / "splash-weight-images";
  }
  if (raw == "~" || raw.starts_with("~/")) {
    if (const char *home = std::getenv("HOME"); home && home[0] != '\0') {
      if (raw.size() == 1) return std::filesystem::path(home);
      return std::filesystem::path(home) / raw.substr(2);
    }
  }
  return std::filesystem::path(raw);
}

bool mmapPinResidency() {
  const char *env = std::getenv("SPLASH_MMAP_PIN");
  return env != nullptr && std::string_view(env) == "1";
}

bool cacheFileMatchesSize(const std::filesystem::path &path, uint64_t expectedBytes) {
  struct stat st {};
  return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 0 &&
         static_cast<uint64_t>(st.st_size) == expectedBytes;
}

std::shared_ptr<MmapMapping> mapCacheFile(const std::filesystem::path &path, uint64_t expectedBytes) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return nullptr;
  struct stat st {};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
      static_cast<uint64_t>(st.st_size) != expectedBytes) {
    ::close(fd);
    return nullptr;
  }
  void *addr = ::mmap(nullptr, static_cast<size_t>(expectedBytes), PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (addr == MAP_FAILED) return nullptr;
  if (expectedBytes > 0) static_cast<void>(::madvise(addr, static_cast<size_t>(expectedBytes), MADV_WILLNEED));
  auto mapping = std::make_shared<MmapMapping>();
  mapping->addr = addr;
  mapping->bytes = expectedBytes;
  return mapping;
}

bool writeCacheFileAtomic(const std::filesystem::path &cachePath, const void *data, uint64_t bytes,
                          std::string &errorOut) {
  std::error_code ec;
  std::filesystem::create_directories(cachePath.parent_path(), ec);
  if (ec) {
    errorOut = ec.message();
    return false;
  }
  uint64_t tid = 0;
  ::pthread_threadid_np(nullptr, &tid);
  const std::filesystem::path tmpPath =
      cachePath.parent_path() /
      (cachePath.stem().string() + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(tid));
  const int fd = ::open(tmpPath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) {
    errorOut = std::strerror(errno);
    return false;
  }
  const auto *ptr = static_cast<const uint8_t *>(data);
  uint64_t remaining = bytes;
  while (remaining > 0) {
    const size_t chunk = static_cast<size_t>(std::min<uint64_t>(remaining, kWriteChunkBytes));
    const ssize_t written = ::write(fd, ptr, chunk);
    if (written < 0) {
      if (errno == EINTR) continue;
      errorOut = std::strerror(errno);
      ::close(fd);
      ::unlink(tmpPath.c_str());
      return false;
    }
    if (written == 0) {
      errorOut = "short write (0 bytes)";
      ::close(fd);
      ::unlink(tmpPath.c_str());
      return false;
    }
    ptr += static_cast<size_t>(written);
    remaining -= static_cast<uint64_t>(written);
  }
  if (::fsync(fd) != 0) {
    errorOut = std::strerror(errno);
    ::close(fd);
    ::unlink(tmpPath.c_str());
    return false;
  }
  if (::close(fd) != 0) {
    errorOut = std::strerror(errno);
    ::unlink(tmpPath.c_str());
    return false;
  }
  if (::rename(tmpPath.c_str(), cachePath.c_str()) != 0) {
    errorOut = std::strerror(errno);
    ::unlink(tmpPath.c_str());
    return false;
  }
  return true;
}

} // namespace

WeightFile WeightImages::load(ImagePlan image) {
  // A restore's writer holds its image in place (restore()).
  if (released_ && restored_) throw std::logic_error("weights load while a restore is under way");
  if (released_) {
    metal::MetalBuffer buffer =
        backend_->reserveBuffer(image.bytes, metal::BufferStorage::Shared, image.component);
    WeightFile file(*backend_, buffer, image.component, image.magic, image.layer, image.type,
                    image.declaredBytes ? image.declaredBytes : buffer.sizeBytes(), contentIdentity_,
                    std::move(image.planned), std::move(image.formats));
    images_.push_back({std::move(image.component), std::move(buffer), std::move(image.write), {}});
    return file;
  }

  const auto cacheDir = mmapWeightCacheDir();
  const uint64_t page = static_cast<uint64_t>(::getpagesize());
  if (cacheDir && image.bytes > 0 && image.bytes % page == 0) {
    const std::string keyInput =
        "splash-mmap-weight-cache-v1\n" + contentIdentity_ + "\n" + image.component + "\n" +
        image.magic + "\n" + std::to_string(image.layer) + "\n" + std::to_string(image.type) +
        "\n" + std::to_string(image.bytes) + "\n" + image.formats;
    const std::filesystem::path cachePath = *cacheDir / (weightDigest(keyInput) + ".bin");

    if (auto mapping = mapCacheFile(cachePath, image.bytes)) {
      metal::MetalBuffer buffer =
          backend_->reserveBuffer(image.bytes, metal::BufferStorage::Shared, image.component);
      void *addr = mapping->addr;
      backend_->restoreWrappedMemory(buffer, addr, std::move(mapping), mmapPinResidency());
      try {
        WeightFile file(*backend_, buffer, image.component, image.magic, image.layer, image.type,
                        image.declaredBytes ? image.declaredBytes : buffer.sizeBytes(), contentIdentity_,
                        image.planned, image.formats);
        images_.push_back({std::move(image.component), std::move(buffer), std::move(image.write), cachePath});
        return file;
      } catch (const WeightStoreError &) {
        std::error_code ec;
        std::filesystem::remove(cachePath, ec);
      }
    }

    metal::MetalBuffer temp =
        backend_->allocateBuffer(image.bytes, metal::BufferStorage::Shared, image.component);
    image.write(contentsOf(temp), temp);
    std::string writeError;
    if (writeCacheFileAtomic(cachePath, temp.contents(), image.bytes, writeError)) {
      temp = {};
      if (auto mapping = mapCacheFile(cachePath, image.bytes)) {
        metal::MetalBuffer buffer =
            backend_->reserveBuffer(image.bytes, metal::BufferStorage::Shared, image.component);
        void *addr = mapping->addr;
        backend_->restoreWrappedMemory(buffer, addr, std::move(mapping), mmapPinResidency());
        WeightFile file(*backend_, buffer, image.component, image.magic, image.layer, image.type,
                        image.declaredBytes ? image.declaredBytes : buffer.sizeBytes(), contentIdentity_,
                        std::move(image.planned), std::move(image.formats));
        images_.push_back({std::move(image.component), std::move(buffer), std::move(image.write), cachePath});
        return file;
      }
      std::fprintf(stderr,
                   "splash: mmap weight cache failed to map %s after write; falling back to RAM\n",
                   cachePath.c_str());
      temp = backend_->allocateBuffer(image.bytes, metal::BufferStorage::Shared, image.component);
      image.write(contentsOf(temp), temp);
    } else {
      std::fprintf(stderr,
                   "splash: mmap weight cache write failed for %s (%s): %s; falling back to RAM\n",
                   image.component.c_str(), cachePath.c_str(), writeError.c_str());
    }
    WeightFile file(*backend_, temp, image.component, image.magic, image.layer, image.type,
                    image.declaredBytes ? image.declaredBytes : temp.sizeBytes(), contentIdentity_,
                    std::move(image.planned), std::move(image.formats));
    images_.push_back({std::move(image.component), std::move(temp), std::move(image.write), {}});
    return file;
  }

  metal::MetalBuffer buffer =
      backend_->allocateBuffer(image.bytes, metal::BufferStorage::Shared, image.component);
  image.write(contentsOf(buffer), buffer);
  WeightFile file(*backend_, buffer, image.component, image.magic, image.layer, image.type,
                  image.declaredBytes ? image.declaredBytes : buffer.sizeBytes(), contentIdentity_,
                  std::move(image.planned), std::move(image.formats));
  images_.push_back({std::move(image.component), std::move(buffer), std::move(image.write), {}});
  return file;
}

WeightImages::~WeightImages() { static_cast<void>(endWrite()); }

std::exception_ptr WeightImages::endWrite() {
  if (!writing_) return nullptr;
  writing_->thread.join();
  const std::exception_ptr failure = writing_->failure;
  writing_.reset();
  return failure;
}

void WeightImages::release() {
  // The next restore writes the image again, so its write's failure, if
  // any, no longer matters.
  static_cast<void>(endWrite());
  // During a restore, only the images it took back hold memory.
  const size_t held = released_ ? restored_ : images_.size();
  for (size_t index = 0; index < held; ++index) backend_->releaseMemory(images_[index].buffer);
  released_ = true;
  restored_ = 0;
}

bool WeightImages::writing() const noexcept {
  return writing_ && !writing_->ended.load(std::memory_order_acquire);
}

bool WeightImages::restore(const metal::AllocationAdmission &admit) {
  if (!released_) throw std::logic_error("weights are not released");
  if (writing()) throw std::logic_error("weights restored while an image is being written");
  if (const std::exception_ptr failure = endWrite()) {
    try {
      std::rethrow_exception(failure);
    } catch (const metal::MetalAllocationError &) {
      // A writer refused memory of its own leaves the image released too.
      backend_->releaseMemory(images_[--restored_].buffer);
      throw;
    }
  }
  if (restored_ < images_.size()) {
    Image &image = images_[restored_];
    bool mapped = false;
    if (!image.cachePath.empty() && cacheFileMatchesSize(image.cachePath, image.buffer.sizeBytes())) {
      const metal::AllocationResult admitted = admit(image.buffer.sizeBytes(), [&] {
        if (auto mapping = mapCacheFile(image.cachePath, image.buffer.sizeBytes())) {
          void *addr = mapping->addr;
          backend_->restoreWrappedMemory(image.buffer, addr, std::move(mapping), mmapPinResidency());
          mapped = true;
        } else {
          backend_->restoreMemory(image.buffer);
        }
      });
      if (!admitted)
        throw metal::MetalAllocationError("unable to restore " + image.component + ": " +
                                              metal::allocationFailureName(admitted.failure),
                                          admitted.failure);
      ++restored_;
    } else {
      const metal::AllocationResult admitted =
          admit(image.buffer.sizeBytes(), [&] { backend_->restoreMemory(image.buffer); });
      if (!admitted)
        throw metal::MetalAllocationError("unable to restore " + image.component + ": " +
                                              metal::allocationFailureName(admitted.failure),
                                          admitted.failure);
      ++restored_;
    }
    if (!mapped) {
      // The image stays in place: load(), the only call that adds one, refuses
      // a restore under way.
      auto writing = std::make_unique<Writing>();
      writing->thread = std::thread([&image, &state = *writing, written = written_] {
        try {
          image.write(contentsOf(image.buffer), image.buffer);
        } catch (...) {
          state.failure = std::current_exception();
        }
        // Ended before the loop wakes, so that the restore() it wakes for finds
        // the write over.
        state.ended.store(true, std::memory_order_release);
        if (written) written();
      });
      writing_ = std::move(writing);
    }
  }
  released_ = restored_ < images_.size() || writing_ != nullptr;
  return !released_;
}

std::vector<WeightImages::Contents> WeightImages::contents() const {
  std::vector<Contents> result;
  for (const Image &image : images_) {
    const auto *bytes = static_cast<const uint8_t *>(image.buffer.contents());
    result.push_back({image.component, {bytes, bytes ? image.buffer.sizeBytes() : 0}});
  }
  return result;
}

unsigned loadThreads() noexcept { return std::max(1u, std::thread::hardware_concurrency()); }

void parallelFor(size_t count, const std::function<void(size_t index, unsigned thread)> &task) {
  struct Work {
    Work(const std::function<void(size_t, unsigned)> &task, size_t count) : task(task), count(count) {}
    const std::function<void(size_t, unsigned)> &task;
    const size_t count;
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::mutex failureMutex;
    std::exception_ptr failure;
  } work(task, count);
  // Each worker takes indices until none is left; libdispatch runs the
  // workers on its own threads.
  dispatch_apply_f(std::min<size_t>(count, loadThreads()), DISPATCH_APPLY_AUTO, &work, [](void *context, size_t thread) {
    auto &work = *static_cast<Work *>(context);
    for (size_t index; !work.failed.load(std::memory_order_relaxed) && (index = work.next++) < work.count;) {
      try {
        work.task(index, static_cast<unsigned>(thread));
      } catch (...) {
        std::lock_guard lock(work.failureMutex);
        if (!work.failure) work.failure = std::current_exception();
        work.failed = true;
      }
    }
  });
  if (work.failure) std::rethrow_exception(work.failure);
}

void writeGdnDecay(const uint8_t *values, uint64_t count, bool bfloat16, uint8_t *to) {
  for (uint64_t i = 0; i < count; ++i) {
    float logarithm;
    if (bfloat16) {
      uint16_t bits;
      std::memcpy(&bits, values + 2 * i, 2);
      logarithm = widenBfloat16(bits);
    } else {
      std::memcpy(&logarithm, values + 4 * i, 4);
    }
    const auto decay = static_cast<float>(-std::exp(static_cast<double>(logarithm)));
    if (!std::isfinite(decay)) throw std::runtime_error("non-finite GDN decay");
    std::memcpy(to + 4 * i, &decay, 4);
  }
}

void zeroUnwritten(std::span<uint8_t> image, std::vector<std::pair<uint64_t, uint64_t>> extents) {
  std::sort(extents.begin(), extents.end());
  uint64_t written = 0;
  for (const auto &[offset, bytes] : extents) {
    if (offset > image.size() || bytes > image.size() - offset)
      throw std::out_of_range("weight image extent is out of bounds");
    if (offset > written) std::memset(image.data() + written, 0, offset - written);
    written = std::max(written, offset + bytes);
  }
  std::memset(image.data() + written, 0, image.size() - written);
}

} // namespace splash::model

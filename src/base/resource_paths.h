#ifndef PLANCK_RESOURCE_PATHS_H
#define PLANCK_RESOURCE_PATHS_H

#include <filesystem>
#include <cstdint>
#include <stdexcept>
#include <vector>

#if defined(__APPLE__)
// Only this stable libSystem C entry point is needed. Recent SDK dyld.h pulls
// in XNU headers with Clang-only assertions that Homebrew GCC cannot parse.
extern "C" int _NSGetExecutablePath(char *, std::uint32_t *);
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <planck/config/paths.h>

namespace Planck::Resources
{
    inline std::filesystem::path executable_path()
    {
#if defined(__APPLE__)
        std::uint32_t size = 0;
        _NSGetExecutablePath(nullptr, &size);
        std::vector<char> buffer(size);
        if (_NSGetExecutablePath(buffer.data(), &size) != 0)
            throw std::runtime_error("Cannot locate Planck executable for resource discovery");
        return std::filesystem::canonical(buffer.data());
#elif defined(__linux__)
        return std::filesystem::canonical("/proc/self/exe");
#elif defined(_WIN32)
        std::vector<wchar_t> buffer(1024);
        for (;;)
        {
            const auto size = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
            if (size == 0)
                throw std::runtime_error("Cannot locate Planck executable for resource discovery");
            if (size < buffer.size())
                return std::filesystem::canonical(std::wstring(buffer.data(), size));
            buffer.resize(buffer.size() * 2);
        }
#else
        throw std::runtime_error("Executable-relative Planck resources are unsupported on this platform");
#endif
    }

    inline bool is_build_executable(const std::filesystem::path &directory)
    {
        const auto build = std::filesystem::weakly_canonical(build_directory);
        if (directory == build)
            return true;
        // Standard multi-configuration generator output directories.
        const auto config = directory.filename().string();
        return directory.parent_path() == build &&
               (config == "Debug" || config == "Release" || config == "RelWithDebInfo" || config == "MinSizeRel");
    }

    inline std::filesystem::path runtime_root()
    {
        const auto directory = executable_path().parent_path();
        if (is_build_executable(directory))
            return build_runtime_directory;
        if (directory.filename() == "bin")
            return directory.parent_path();
        throw std::runtime_error("Planck executable must run from its configured build directory or an installation's bin directory");
    }

    inline std::filesystem::path basis_directory()
    {
        if (is_build_executable(executable_path().parent_path()))
            return source_basis_directory;
        return runtime_root() / "share" / "basis-sets";
    }
}

#endif

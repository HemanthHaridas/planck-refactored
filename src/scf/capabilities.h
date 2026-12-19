#ifndef SCF_CAPABILITIES_H
#define SCF_CAPABILITIES_H

#include <expected>
#include <string>

#include "base/types.h"

// Capabilities (A3 H2, docs/DRIVER_SERVICES_SCOPE.md): refuse, by name, any
// combination the HF workflows do not support. Each check returns the refusal
// message; none computes anything. The KS twin is dft/capabilities.h.
namespace HartreeFock::SCF
{
    // Requests that exclude each other whatever the method or functional. Both
    // binaries call it first, before counterpoise splits the molecule.
    std::expected<void, std::string> validate_request_support(const HartreeFock::Calculator &calculator);
    std::expected<void, std::string> validate_spherical_support(const HartreeFock::Calculator &calculator);
    std::expected<void, std::string> validate_ri_mp2_support(const HartreeFock::Calculator &calculator);
    std::expected<void, std::string> validate_ri_jk_support(const HartreeFock::Calculator &calculator);
    // The references and workflows each post-HF method runs with (the table in
    // capabilities.cpp), decided from the input, before any integral or SCF.
    std::expected<void, std::string> validate_method_support(const HartreeFock::Calculator &calculator);
} // namespace HartreeFock::SCF

#endif // SCF_CAPABILITIES_H

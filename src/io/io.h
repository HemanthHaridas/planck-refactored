#ifndef HF_IO_H
#define HF_IO_H

#include <expected>
#include <fstream>
#include <istream>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "base/types.h"

namespace HartreeFock
{
    namespace IO
    {
        using SectionMap = std::unordered_map<std::string, std::vector<std::string>>;

        // Resolves a libxc functional name or numeric id to its id. The parser has
        // no libxc of its own: front ends that link libxc pass
        // DFT::XC::functional_id; the others pass nothing, and a custom functional
        // name is then rejected as unavailable in that executable.
        using FunctionalResolver = std::expected<int, std::string> (*)(std::string_view);

        std::expected<SectionMap, std::string> _split_into_sections(std::istream &input);

        std::expected<void, std::string> _parse_control(const std::vector<std::string> &lines, HartreeFock::CalculationType &calculation, HartreeFock::OptionsBasis &basis, HartreeFock::OptionsOutput &output);
        std::expected<void, std::string> _parse_scf(const std::vector<std::string> &lines, HartreeFock::OptionsSCF &scf, HartreeFock::PostHF &correlation, HartreeFock::OptionsIntegral &integral, HartreeFock::OptionsActiveSpace &active_space, HartreeFock::OptionsMP2 &mp2);
        std::expected<void, std::string> _parse_dft(const std::vector<std::string> &lines, HartreeFock::OptionsDFT &dft, FunctionalResolver resolve_functional = nullptr);
        std::expected<void, std::string> _parse_pcm(const std::vector<std::string> &lines, HartreeFock::OptionsSolvation &solvation);
        std::expected<void, std::string> _parse_geom(const std::vector<std::string> &lines, HartreeFock::OptionsGeometry &geom, HartreeFock::OptCoords &opt_coords, double &imag_follow_step, double &geomopt_grad_tol);
        std::expected<void, std::string> _parse_coords(const std::vector<std::string> &lines, HartreeFock::Molecule &molecule, HartreeFock::CoordType coord_type);
        std::expected<void, std::string> _parse_constraints(const std::vector<std::string> &lines, std::vector<HartreeFock::GeomConstraint> &constraints);
        std::expected<void, std::string> _parse_bsse(const std::vector<std::string> &lines, HartreeFock::OptionsBSSE &bsse);

        // Public API
        std::expected<void, std::string> parse_input(std::ifstream &input, HartreeFock::Calculator &calculator, FunctionalResolver resolve_functional = nullptr);
    } // namespace IO
} // namespace HartreeFock

#endif // !HF_IO_H

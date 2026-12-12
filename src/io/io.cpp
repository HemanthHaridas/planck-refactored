#include <algorithm>
#include <cctype>
#include <cmath>
#include <format>
#include <fstream>
#include <functional>
#include <iostream>
#include <numbers>
#include <numeric>

#include <Eigen/Geometry>

#include "io.h"
#include "io/logging.h"
#include "lookup/elements.h"

namespace HartreeFock::IO
{
    using SectionMap = std::unordered_map<std::string, std::vector<std::string>>;
    using ParseHandler = std::function<std::expected<void, std::string>(const std::string &)>;

    static void log_parse_exception_detail(
        const std::string &context,
        const std::exception &error)
    {
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Debug,
            "Input Parser :",
            std::format("{} ignored exception detail: {}", context, error.what()));
    }

    // Helper functions
    static void trim(std::string &s)
    {
        const auto first = s.find_first_not_of(" \t");
        if (first == std::string::npos)
        {
            s.clear();
            return;
        }

        const auto last = s.find_last_not_of(" \t");
        s = s.substr(first, last - first + 1);
    }

    static std::string toLower(const std::string &parsedString)
    {
        std::string lowerString = parsedString;
        std::transform(lowerString.begin(), lowerString.end(), lowerString.begin(), [](unsigned char c)
                       { return std::tolower(c); });
        return lowerString;
    }

    static std::string strip_inline_comment(std::string line)
    {
        if (const auto pos = line.find('#'); pos != std::string::npos)
            line.erase(pos);
        trim(line);
        return line;
    }

    // A coordinate-line atom token can mark a counterpoise ghost atom in any of
    // three forms: "Gh(O)", "@O", or "O:". The ghost keeps the element's basis
    // set but carries no nuclear charge or electrons. Returns the bare element
    // symbol with the ghost decoration stripped, and reports whether it was a
    // ghost. Case-insensitive on the "Gh" prefix.
    struct ParsedAtomToken
    {
        std::string symbol;
        bool is_ghost = false;
    };

    static ParsedAtomToken parse_atom_token(const std::string &token)
    {
        ParsedAtomToken parsed;

        // "@O"
        if (!token.empty() && token.front() == '@')
        {
            parsed.is_ghost = true;
            parsed.symbol = token.substr(1);
            return parsed;
        }

        // "O:"
        if (!token.empty() && token.back() == ':')
        {
            parsed.is_ghost = true;
            parsed.symbol = token.substr(0, token.size() - 1);
            return parsed;
        }

        // "Gh(O)" / "gh(O)" / "GH(O)"
        if (token.size() >= 4 && (token[2] == '(') && token.back() == ')' &&
            std::tolower(static_cast<unsigned char>(token[0])) == 'g' &&
            std::tolower(static_cast<unsigned char>(token[1])) == 'h')
        {
            parsed.is_ghost = true;
            parsed.symbol = token.substr(3, token.size() - 4);
            return parsed;
        }

        parsed.symbol = token;
        return parsed;
    }

    static std::expected<int, std::string> resolve_libxc_name_or_id(
        const std::string &value,
        const std::string &label,
        FunctionalResolver resolve_functional)
    {
        if (resolve_functional == nullptr)
        {
            return std::unexpected(
                std::format("{} {} (libxc support is unavailable in this executable)",
                            label,
                            value));
        }
        auto resolved = resolve_functional(value);
        if (!resolved)
        {
            return std::unexpected(
                std::format("{} {} (and libxc resolution failed: {})",
                            label,
                            value,
                            resolved.error()));
        }
        return resolved;
    }

    static std::expected<bool, std::string> toBool(const std::string &parsedString)
    {
        std::string key = toLower(parsedString);

        if (key == ".true." || key == "true" || key == "1" || key == "yes")
        {
            return true;
        }

        if (key == ".false." || key == "false" || key == "0" || key == "no")
        {
            return false;
        }

        return std::unexpected("Invalid boolean value: " + parsedString);
    }

    static std::expected<std::vector<HartreeFock::IrrepCount>, std::string> parse_irrep_count_list(
        std::istringstream &iss,
        const std::string &keyword)
    {
        std::vector<HartreeFock::IrrepCount> counts;
        std::string token;
        while (iss >> token)
        {
            std::string irrep;
            std::string count_text;

            const std::size_t sep = token.find_first_of("=:");
            if (sep != std::string::npos)
            {
                irrep = token.substr(0, sep);
                count_text = token.substr(sep + 1);
                if (irrep.empty() || count_text.empty())
                    return std::unexpected(keyword + " expects irrep/count pairs");
            }
            else
            {
                irrep = token;
                if (!(iss >> count_text))
                    return std::unexpected(keyword + " expects irrep/count pairs");
            }

            trim(irrep);
            trim(count_text);
            if (irrep.empty() || count_text.empty())
                return std::unexpected(keyword + " expects irrep/count pairs");

            int count = 0;
            try
            {
                count = std::stoi(count_text);
            }
            catch (const std::exception &e)
            {
                log_parse_exception_detail(keyword, e);
                return std::unexpected(keyword + " counts must be integers");
            }
            if (count < 0)
                return std::unexpected(keyword + " counts must be non-negative");

            counts.push_back({irrep, count});
        }

        if (counts.empty())
            return std::unexpected(keyword + " requires at least one irrep/count pair");
        return counts;
    }

    static std::expected<std::vector<int>, std::string> parse_int_list(
        std::istringstream &iss,
        const std::string &keyword)
    {
        std::vector<int> values;
        std::string token;
        while (iss >> token)
        {
            try
            {
                values.push_back(std::stoi(token));
            }
            catch (const std::exception &e)
            {
                log_parse_exception_detail(keyword, e);
                return std::unexpected(keyword + " requires integer values");
            }
        }

        if (values.empty())
            return std::unexpected(keyword + " requires at least one integer");
        return values;
    }

    // split the input file into sections
    std::expected<SectionMap, std::string> _split_into_sections(std::istream &input)
    {
        SectionMap sections;
        std::string line;
        std::string current;
        bool in_section = false;

        while (std::getline(input, line))
        {
            line = strip_inline_comment(line);

            if (line.empty())
                continue;

            if (line.front() == '%')
            {
                // remove leading '%' and trailing whitespace
                std::string tag = toLower(line.substr(1));
                trim(tag);

                // end tag?
                if (tag.rfind("end_", 0) == 0) // starts with "end_"
                {
                    std::string end_name = tag.substr(4);
                    trim(end_name);

                    if (!in_section)
                        return std::unexpected("end without active section: " + end_name);

                    if (end_name != current)
                        return std::unexpected("Mismatched end section. Expected end " + current + ", got end " + end_name);

                    current.clear();
                    in_section = false;
                    continue;
                }

                // start tag
                if (tag.rfind("begin_", 0) != 0)
                    return std::unexpected("Invalid section tag: " + tag + " (expected %begin_<name> or %end_<name>)");

                if (in_section)
                    return std::unexpected("Nested section " + tag + " inside " + current);

                current = tag.substr(6);
                in_section = true;
                sections[current]; // create entry
                continue;
            }

            if (in_section)
            {
                sections[current].push_back(line);
            }
        }

        if (in_section)
            return std::unexpected("Unterminated section: " + current);

        if (sections.empty())
            return std::unexpected("No sections found in input");

        return sections;
    }

    template <typename T>
    std::expected<T, std::string> map_string_enum(const std::string &value);

    template <typename T>
    static std::expected<T, std::string> lookup_enum(
        const std::unordered_map<std::string, T> &table,
        const std::string &value,
        const std::string &label)
    {
        const auto lowered = toLower(value);
        auto it = table.find(lowered);
        if (it != table.end())
            return it->second;
        return std::unexpected(label + value);
    }

    template <>
    std::expected<HartreeFock::CalculationType, std::string>
    map_string_enum<HartreeFock::CalculationType>(const std::string &value)
    {
        static const std::unordered_map<std::string, HartreeFock::CalculationType> _table =
            {
                // All possible combinations
                {"energy", HartreeFock::CalculationType::SinglePoint},
                {"geomopt", HartreeFock::CalculationType::GeomOpt},
                {"freq", HartreeFock::CalculationType::Frequency},
                {"optfreq", HartreeFock::CalculationType::GeomOptFrequency},
                {"geomoptfreq", HartreeFock::CalculationType::GeomOptFrequency},
                {"geomopt+freq", HartreeFock::CalculationType::GeomOptFrequency},
                {"geomopt_freq", HartreeFock::CalculationType::GeomOptFrequency},
                {"gradient", HartreeFock::CalculationType::Gradient},

                {"sp", HartreeFock::CalculationType::SinglePoint},
                {"opt", HartreeFock::CalculationType::GeomOpt},
                {"frequency", HartreeFock::CalculationType::Frequency},
                {"opt+freq", HartreeFock::CalculationType::GeomOptFrequency},
                {"opt_freq", HartreeFock::CalculationType::GeomOptFrequency},
                {"grad", HartreeFock::CalculationType::Gradient},

                {"imagfollow", HartreeFock::CalculationType::ImaginaryFollow},
                {"imag_follow", HartreeFock::CalculationType::ImaginaryFollow},
                {"irc_follow", HartreeFock::CalculationType::ImaginaryFollow},

                {"tddft", HartreeFock::CalculationType::LinearResponse},
                {"td-dft", HartreeFock::CalculationType::LinearResponse},
                {"td_dft", HartreeFock::CalculationType::LinearResponse},
                {"linearresponse", HartreeFock::CalculationType::LinearResponse},
                {"linear_response", HartreeFock::CalculationType::LinearResponse},
                {"linear-response", HartreeFock::CalculationType::LinearResponse},
                {"lr", HartreeFock::CalculationType::LinearResponse}};

        return lookup_enum(_table, value, "Invalid Calculation Type : ");
    }

    template <>
    std::expected<HartreeFock::Verbosity, std::string>
    map_string_enum<HartreeFock::Verbosity>(const std::string &value)
    {
        static const std::unordered_map<std::string, HartreeFock::Verbosity> _table =
            {
                // All possible combinations
                {"silent", HartreeFock::Verbosity::Silent},
                {"minimal", HartreeFock::Verbosity::Minimal},
                {"normal", HartreeFock::Verbosity::Normal},
                {"verbose", HartreeFock::Verbosity::Verbose},
                {"debug", HartreeFock::Verbosity::Debug}};

        return lookup_enum(_table, value, "Invalid Verbosity : ");
    }

    template <>
    std::expected<HartreeFock::BasisType, std::string>
    map_string_enum<HartreeFock::BasisType>(const std::string &value)
    {
        static const std::unordered_map<std::string, HartreeFock::BasisType> _table =
            {
                {"cartesian", HartreeFock::BasisType::Cartesian},
                {"spherical", HartreeFock::BasisType::Spherical}};

        return lookup_enum(_table, value, "Invalid BasisType : ");
    }

    template <>
    std::expected<HartreeFock::OptCoords, std::string>
    map_string_enum<HartreeFock::OptCoords>(const std::string &value)
    {
        static const std::unordered_map<std::string, HartreeFock::OptCoords> _table =
            {
                {"cartesian", HartreeFock::OptCoords::Cartesian},
                {"internal", HartreeFock::OptCoords::Internal},
                {"ic", HartreeFock::OptCoords::Internal},
                {"gic", HartreeFock::OptCoords::Internal}};

        return lookup_enum(_table, value, "Invalid OptCoords : ");
    }

    template <>
    std::expected<HartreeFock::DFTGridQuality, std::string>
    map_string_enum<HartreeFock::DFTGridQuality>(const std::string &value)
    {
        static const std::unordered_map<std::string, HartreeFock::DFTGridQuality> _table =
            {
                {"coarse", HartreeFock::DFTGridQuality::Coarse},
                {"normal", HartreeFock::DFTGridQuality::Normal},
                {"fine", HartreeFock::DFTGridQuality::Fine},
                {"ultrafine", HartreeFock::DFTGridQuality::UltraFine},
                {"ultra-fine", HartreeFock::DFTGridQuality::UltraFine},
                {"ultra_fine", HartreeFock::DFTGridQuality::UltraFine}};

        return lookup_enum(_table, value, "Invalid DFTGridQuality : ");
    }

    template <>
    std::expected<HartreeFock::XCExchangeFunctional, std::string>
    map_string_enum<HartreeFock::XCExchangeFunctional>(const std::string &value)
    {
        static const std::unordered_map<std::string, HartreeFock::XCExchangeFunctional> _table =
            {
                {"custom", HartreeFock::XCExchangeFunctional::Custom},
                {"slater", HartreeFock::XCExchangeFunctional::Slater},
                {"lda", HartreeFock::XCExchangeFunctional::Slater},
                {"lda_x", HartreeFock::XCExchangeFunctional::Slater},
                {"lda_x_slater", HartreeFock::XCExchangeFunctional::Slater},
                {"b88", HartreeFock::XCExchangeFunctional::B88},
                {"becke88", HartreeFock::XCExchangeFunctional::B88},
                {"gga_x_b88", HartreeFock::XCExchangeFunctional::B88},
                {"pw91", HartreeFock::XCExchangeFunctional::PW91},
                {"gga_x_pw91", HartreeFock::XCExchangeFunctional::PW91},
                {"pbe", HartreeFock::XCExchangeFunctional::PBE},
                {"gga_x_pbe", HartreeFock::XCExchangeFunctional::PBE},
                {"b3lyp", HartreeFock::XCExchangeFunctional::B3LYP},
                {"hyb_gga_xc_b3lyp", HartreeFock::XCExchangeFunctional::B3LYP},
                {"pbe0", HartreeFock::XCExchangeFunctional::PBE0},
                {"pbeh", HartreeFock::XCExchangeFunctional::PBE0},
                {"pbe1pbe", HartreeFock::XCExchangeFunctional::PBE0},
                {"hyb_gga_xc_pbeh", HartreeFock::XCExchangeFunctional::PBE0}};

        return lookup_enum(_table, value, "Invalid XC exchange functional : ");
    }

    template <>
    std::expected<HartreeFock::XCCorrelationFunctional, std::string>
    map_string_enum<HartreeFock::XCCorrelationFunctional>(const std::string &value)
    {
        static const std::unordered_map<std::string, HartreeFock::XCCorrelationFunctional> _table =
            {
                {"custom", HartreeFock::XCCorrelationFunctional::Custom},
                {"vwn", HartreeFock::XCCorrelationFunctional::VWN5},
                {"vwn5", HartreeFock::XCCorrelationFunctional::VWN5},
                {"lda_c_vwn", HartreeFock::XCCorrelationFunctional::VWN5},
                {"lda_c_vwn_5", HartreeFock::XCCorrelationFunctional::VWN5},
                {"lyp", HartreeFock::XCCorrelationFunctional::LYP},
                {"gga_c_lyp", HartreeFock::XCCorrelationFunctional::LYP},
                {"p86", HartreeFock::XCCorrelationFunctional::P86},
                {"gga_c_p86", HartreeFock::XCCorrelationFunctional::P86},
                {"pw91", HartreeFock::XCCorrelationFunctional::PW91},
                {"gga_c_pw91", HartreeFock::XCCorrelationFunctional::PW91},
                {"pbe", HartreeFock::XCCorrelationFunctional::PBE},
                {"gga_c_pbe", HartreeFock::XCCorrelationFunctional::PBE}};

        return lookup_enum(_table, value, "Invalid XC correlation functional : ");
    }

    template <>
    std::expected<HartreeFock::LinearResponseMethod, std::string>
    map_string_enum<HartreeFock::LinearResponseMethod>(const std::string &value)
    {
        static const std::unordered_map<std::string, HartreeFock::LinearResponseMethod> _table =
            {
                {"tda", HartreeFock::LinearResponseMethod::TDA},
                {"casida", HartreeFock::LinearResponseMethod::Casida},
                {"full", HartreeFock::LinearResponseMethod::Casida},
                {"full_casida", HartreeFock::LinearResponseMethod::Casida},
                {"full-casida", HartreeFock::LinearResponseMethod::Casida}};

        return lookup_enum(_table, value, "Invalid linear-response method : ");
    }

    template <>
    std::expected<HartreeFock::LinearResponseSpin, std::string>
    map_string_enum<HartreeFock::LinearResponseSpin>(const std::string &value)
    {
        static const std::unordered_map<std::string, HartreeFock::LinearResponseSpin> _table =
            {
                {"auto", HartreeFock::LinearResponseSpin::Auto},
                {"singlet", HartreeFock::LinearResponseSpin::Singlet},
                {"triplet", HartreeFock::LinearResponseSpin::Triplet},
                {"spinconserving", HartreeFock::LinearResponseSpin::SpinConserving},
                {"spin_conserving", HartreeFock::LinearResponseSpin::SpinConserving},
                {"spin-conserving", HartreeFock::LinearResponseSpin::SpinConserving},
                {"unrestricted", HartreeFock::LinearResponseSpin::SpinConserving}};

        return lookup_enum(_table, value, "Invalid linear-response spin mode : ");
    }

    template <>
    std::expected<HartreeFock::SolvationModel, std::string>
    map_string_enum<HartreeFock::SolvationModel>(const std::string &value)
    {
        static const std::unordered_map<std::string, HartreeFock::SolvationModel> _table =
            {
                {"none", HartreeFock::SolvationModel::None},
                {"pcm", HartreeFock::SolvationModel::PCM},
                {"cpcm", HartreeFock::SolvationModel::PCM}};

        return lookup_enum(_table, value, "Invalid SolvationModel : ");
    }

    std::expected<void, std::string> _parse_control(const std::vector<std::string> &lines, HartreeFock::CalculationType &calculation, HartreeFock::OptionsBasis &basis, HartreeFock::OptionsOutput &output)
    {
        // (key, value) pairs
        const std::unordered_map<std::string, ParseHandler> _control_map =
            {
                {"basis", [&basis](const std::string &value) -> std::expected<void, std::string>
                 {
                     basis._basis_name = value;
                     return std::expected<void, std::string>{};
                 }},
                {"basis_type", [&basis](const std::string &value) -> std::expected<void, std::string>
                 {
                     auto parsed = map_string_enum<HartreeFock::BasisType>(value);
                     if (!parsed)
                         return std::unexpected(parsed.error());
                     basis._basis = *parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"calculation", [&calculation](const std::string &value) -> std::expected<void, std::string>
                 {
                     auto parsed = map_string_enum<HartreeFock::CalculationType>(value);
                     if (!parsed)
                         return std::unexpected(parsed.error());
                     calculation = *parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"verbosity", [&output](const std::string &value) -> std::expected<void, std::string>
                 {
                     auto parsed = map_string_enum<HartreeFock::Verbosity>(value);
                     if (!parsed)
                         return std::unexpected(parsed.error());
                     output._verbosity = *parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"basis_path", [&basis](const std::string &value) -> std::expected<void, std::string>
                 {
                     basis._basis_path = value;
                     return std::expected<void, std::string>{};
                 }},

                {"print_populations", [&output](const std::string &value) -> std::expected<void, std::string>
                 {
                     auto parsed = toBool(value);
                     if (!parsed)
                         return std::unexpected(parsed.error());
                     output._print_populations = *parsed;
                     return std::expected<void, std::string>{};
                 }},

                {"polarizability", [&output](const std::string &value) -> std::expected<void, std::string>
                 {
                     auto parsed = toBool(value);
                     if (!parsed)
                         return std::unexpected(parsed.error());
                     output._polarizability = *parsed;
                     return std::expected<void, std::string>{};
                 }},

                {"raman", [&output](const std::string &value) -> std::expected<void, std::string>
                 {
                     auto parsed = toBool(value);
                     if (!parsed)
                         return std::unexpected(parsed.error());
                     output._raman = *parsed;
                     return std::expected<void, std::string>{};
                 }},

                {"laser_wavelength", [&output](const std::string &value) -> std::expected<void, std::string>
                 {
                     try
                     {
                         output._laser_wavelength_nm = std::stod(value);
                     }
                     catch (...)
                     {
                         return std::unexpected("laser_wavelength must be a number (nm), got '" + value + "'");
                     }
                     if (!(output._laser_wavelength_nm > 0.0))
                         return std::unexpected("laser_wavelength must be positive (nm)");
                     return std::expected<void, std::string>{};
                 }}};

        for (const std::string line : lines)
        {
            std::istringstream _iss(line);
            std::string key, value;

            // Check if there exists a (key, value) pair
            if (!(_iss >> key >> value))
            {
                return std::unexpected("Missing value for control keyword: " + key);
            }

            key = toLower(key);

            // Find the (key, value) pair
            if (auto it = _control_map.find(key); it != _control_map.end())
            {
                try
                {
                    auto parsed = it->second(value);
                    if (!parsed)
                        return std::unexpected(std::string("Error parsing control '") + key + "': " + parsed.error());
                }
                catch (const std::exception &e)
                {
                    return std::unexpected(std::string("Error parsing control '") + key + "': " + e.what());
                }
            }
            else
            {
                return std::unexpected("Unknown control keyword: " + key);
            }
        }

        return {};
    }

    template <>
    std::expected<HartreeFock::SCFGuess, std::string>
    map_string_enum<HartreeFock::SCFGuess>(const std::string &value)
    {
        static const std::unordered_map<std::string, HartreeFock::SCFGuess> _table =
            {
                {"hcore", HartreeFock::SCFGuess::HCore},
                {"sad", HartreeFock::SCFGuess::SAD},
                {"read", HartreeFock::SCFGuess::ReadDensity}, // backward compat alias
                {"density", HartreeFock::SCFGuess::ReadDensity},
                {"full", HartreeFock::SCFGuess::ReadFull},
            };

        return lookup_enum(_table, value, "Invalid SCFGuess: ");
    }

    template <>
    std::expected<HartreeFock::SCFMode, std::string>
    map_string_enum<HartreeFock::SCFMode>(const std::string &value)
    {
        static const std::unordered_map<std::string, HartreeFock::SCFMode> _table =
            {
                {"conventional", HartreeFock::SCFMode::Conventional},
                {"direct", HartreeFock::SCFMode::Direct},
                {"auto", HartreeFock::SCFMode::Auto}};

        return lookup_enum(_table, value, "Invalid SCFMode: ");
    }

    template <>
    std::expected<HartreeFock::SCFType, std::string>
    map_string_enum<HartreeFock::SCFType>(const std::string &value)
    {
        static const std::unordered_map<std::string, HartreeFock::SCFType> _table =
            {
                // All possible combinations
                {"rhf", HartreeFock::SCFType::RHF},
                {"rohf", HartreeFock::SCFType::ROHF},
                {"uhf", HartreeFock::SCFType::UHF},
                {"rks", HartreeFock::SCFType::RHF},
                {"uks", HartreeFock::SCFType::UHF}};

        return lookup_enum(_table, value, "Invalid SCFType : ");
    }

    // The generated CC routes, one row per keyword: route, excitation rank, and
    // whether (T) follows the rank-2 CCSD. The parser takes the enum and the
    // rank from this one table, so the two cannot drift.
    //
    // Both routes carry the rank on OptionsSCF::_cc_generated_rank, so a new
    // rank needs no enum member or driver branch; PLANCK_CC_MAXORDER is the
    // ceiling, and the registry refuses ranks the build did not generate. UCC
    // needs -DPLANCK_CC_UCC=ON.
    //
    // Spellings, the same rule on both sides: every rank 2-6 has an `X_gen`
    // name and a numeric `ccN` / `uccN` name. The plain method name means the
    // generated route only where no hand-written solver claims it (ranks 4-6);
    // `ccsd`, `ccsdt`, `uccsd`, `uccsdt` stay the hand-written solvers.
    //
    // The numeric names mean rank N, not the CC2/CC3/CCn models of the
    // literature (docs/CC_APPROXIMATE_MODELS_SCOPE.md, step 0).
    struct GeneratedCCKeyword
    {
        HartreeFock::PostHF route;
        int rank;
        bool triples;
    };

    static const GeneratedCCKeyword *generated_cc_keyword(const std::string &value)
    {
        using P = HartreeFock::PostHF;
        static const std::unordered_map<std::string, GeneratedCCKeyword> table = {
            // Restricted. Rank 2 is built in every build and is the CCSD
            // behind ccsd(t) (the hand-written RCCSD is spin-orbital and
            // 48-59x slower, docs/CCSD_T_SIZE_SCOPE.md). Rank 3 needs
            // -DPLANCK_CC_ARBITRARY_LOWER_RANKS=ON; it gives spatial
            // amplitudes that can seed a rank-4 run through .ccamp.
            {"ccsd_gen", {P::RCCGEN, 2, false}},
            {"cc2", {P::RCCGEN, 2, false}},
            {"ccsd(t)", {P::RCCGEN, 2, true}},
            {"ccsdt_gen", {P::RCCGEN, 3, false}},
            {"cc3", {P::RCCGEN, 3, false}},
            {"ccsdtq_gen", {P::RCCGEN, 4, false}},
            {"ccsdtq", {P::RCCGEN, 4, false}},
            {"cc4", {P::RCCGEN, 4, false}},
            {"ccsdtqp_gen", {P::RCCGEN, 5, false}},
            {"ccsdtqp", {P::RCCGEN, 5, false}},
            {"cc5", {P::RCCGEN, 5, false}},
            {"ccsdtqph_gen", {P::RCCGEN, 6, false}},
            {"ccsdtqph", {P::RCCGEN, 6, false}},
            {"cc6", {P::RCCGEN, 6, false}},
            // Unrestricted.
            {"uccsd_gen", {P::UCCGEN, 2, false}},
            {"ucc2", {P::UCCGEN, 2, false}},
            {"uccsd(t)", {P::UCCGEN, 2, true}},
            {"uccsdt_gen", {P::UCCGEN, 3, false}},
            {"ucc3", {P::UCCGEN, 3, false}},
            {"uccsdtq_gen", {P::UCCGEN, 4, false}},
            {"uccsdtq", {P::UCCGEN, 4, false}},
            {"ucc4", {P::UCCGEN, 4, false}},
            {"uccsdtqp_gen", {P::UCCGEN, 5, false}},
            {"uccsdtqp", {P::UCCGEN, 5, false}},
            {"ucc5", {P::UCCGEN, 5, false}},
            {"uccsdtqph_gen", {P::UCCGEN, 6, false}},
            {"uccsdtqph", {P::UCCGEN, 6, false}},
            {"ucc6", {P::UCCGEN, 6, false}},
        };
        const auto it = table.find(value);
        return it == table.end() ? nullptr : &it->second;
    }

    template <>
    std::expected<HartreeFock::PostHF, std::string>
    map_string_enum<HartreeFock::PostHF>(const std::string &value)
    {
        if (const GeneratedCCKeyword *g = generated_cc_keyword(value))
            return g->route;
        static const std::unordered_map<std::string, HartreeFock::PostHF> _table =
            {
                // All possible combinations
                {"rmp2", HartreeFock::PostHF::RMP2},
                {"ump2", HartreeFock::PostHF::UMP2},
                {"ccsd", HartreeFock::PostHF::RCCSD},
                {"uccsd", HartreeFock::PostHF::UCCSD},
                {"ccsdt", HartreeFock::PostHF::RCCSDT},
                {"uccsdt", HartreeFock::PostHF::UCCSDT},
                {"casscf", HartreeFock::PostHF::CASSCF},
                {"rasscf", HartreeFock::PostHF::RASSCF},
                {"fci", HartreeFock::PostHF::FCI},
                {"fciqmc", HartreeFock::PostHF::FCIQMC},
            };

        return lookup_enum(_table, value, "Invalid Correlation : ");
    }

    template <>
    std::expected<HartreeFock::IntegralMethod, std::string>
    map_string_enum<HartreeFock::IntegralMethod>(const std::string &value)
    {
        static const std::unordered_map<std::string, HartreeFock::IntegralMethod> _table =
            {
                {"obara-saika", HartreeFock::IntegralMethod::ObaraSaika},
                {"os", HartreeFock::IntegralMethod::ObaraSaika},
                {"rys", HartreeFock::IntegralMethod::RysQuadrature},
                {"rys-quadrature", HartreeFock::IntegralMethod::RysQuadrature},
                {"head-gordon-pople", HartreeFock::IntegralMethod::HeadGordonPople},
                {"hgp", HartreeFock::IntegralMethod::HeadGordonPople},
                {"auto", HartreeFock::IntegralMethod::Auto},
            };

        return lookup_enum(_table, value, "Invalid Correlation : ");
    }

    std::expected<void, std::string> _parse_scf(const std::vector<std::string> &lines, HartreeFock::OptionsSCF &scf, HartreeFock::PostHF &correlation, HartreeFock::OptionsIntegral &integral, HartreeFock::OptionsActiveSpace &active_space, HartreeFock::OptionsMP2 &mp2, HartreeFock::OptionsFCIQMC &fciqmc)
    {
        // (key, value) pairs
        const std::unordered_map<std::string, ParseHandler> _scf_map =
            {
                {"scf_type", [&scf](const std::string &value) -> std::expected<void, std::string>
                 {
                     auto parsed = map_string_enum<HartreeFock::SCFType>(value);
                     if (!parsed)
                         return std::unexpected(parsed.error());
                     scf._scf = *parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"diis_dim", [&scf](const std::string &value) -> std::expected<void, std::string>
                 {
                     scf._DIIS_dim = std::stoi(value);
                     return std::expected<void, std::string>{};
                 }},
                {"max_cycles", [&scf](const std::string &value) -> std::expected<void, std::string>
                 {
                     scf._max_cycles = std::stoi(value);
                     return std::expected<void, std::string>{};
                 }},
                {"tol_energy", [&scf](const std::string &value) -> std::expected<void, std::string>
                 {
                     scf._tol_energy = std::stod(value);
                     return std::expected<void, std::string>{};
                 }},
                {"tol_density", [&scf](const std::string &value) -> std::expected<void, std::string>
                 {
                     scf._tol_density = std::stod(value);
                     return std::expected<void, std::string>{};
                 }},
                {"threshold", [&scf](const std::string &value) -> std::expected<void, std::string>
                 {
                     scf._threshold = std::stoi(value);
                     return std::expected<void, std::string>{};
                 }},

                {"correlation", [&correlation, &scf](const std::string &value) -> std::expected<void, std::string>
                 {
                     auto parsed = map_string_enum<HartreeFock::PostHF>(value);
                     if (!parsed)
                         return std::unexpected(parsed.error());
                     correlation = *parsed;
                     // Rank and (T) for the generated routes, from the same table
                     // that chose the route.
                     const GeneratedCCKeyword *g = generated_cc_keyword(value);
                     scf._cc_triples = g && g->triples;
                     if (g)
                         scf._cc_generated_rank = g->rank;
                     return std::expected<void, std::string>{};
                 }},
                {"engine", [&integral](const std::string &value) -> std::expected<void, std::string>
                 {
                     auto parsed = map_string_enum<HartreeFock::IntegralMethod>(value);
                     if (!parsed)
                         return std::unexpected(parsed.error());
                     integral._engine = *parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"tol_eri", [&integral](const std::string &value) -> std::expected<void, std::string>
                 {
                     integral._tol_eri = std::stod(value);
                     return std::expected<void, std::string>{};
                 }},

                {"guess", [&scf](const std::string &value) -> std::expected<void, std::string>
                 {
                     auto parsed = map_string_enum<HartreeFock::SCFGuess>(value);
                     if (!parsed)
                         return std::unexpected(parsed.error());
                     scf._guess = *parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"level_shift", [&scf](const std::string &value) -> std::expected<void, std::string>
                 {
                     scf._level_shift = std::stod(value);
                     return std::expected<void, std::string>{};
                 }},
                {"cc_damping", [&scf](const std::string &value) -> std::expected<void, std::string>
                 {
                     scf._cc_damping = std::stod(value);
                     return std::expected<void, std::string>{};
                 }},
                {"cc_max_memory_gb", [&scf](const std::string &value) -> std::expected<void, std::string>
                 {
                     scf._cc_max_memory_gb = std::stod(value);
                     return std::expected<void, std::string>{};
                 }},
                {"cc_warm_start", [&scf](const std::string &value) -> std::expected<void, std::string>
                 {
                     auto parsed = toBool(value);
                     if (!parsed)
                         return std::unexpected(parsed.error());
                     scf._cc_warm_start = *parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"cc_lambda", [&scf](const std::string &value) -> std::expected<void, std::string>
                 {
                     auto parsed = toBool(value);
                     if (!parsed)
                         return std::unexpected(parsed.error());
                     scf._cc_lambda = *parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"cc_density", [&scf](const std::string &value) -> std::expected<void, std::string>
                 {
                     auto parsed = toBool(value);
                     if (!parsed)
                         return std::unexpected(parsed.error());
                     scf._cc_density = *parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"rccsdt_backend", [&scf](const std::string &value) -> std::expected<void, std::string>
                 {
                     if (value != "auto" && value != "determinant" && value != "tensor" && value != "optimized")
                         return std::unexpected("rccsdt_backend must be auto, determinant, tensor or optimized, not '" + value + "'");
                     scf._rccsdt_backend = value;
                     return std::expected<void, std::string>{};
                 }},
                {"scf_soscf_start", [&scf](const std::string &value) -> std::expected<void, std::string>
                 {
                     scf._scf_soscf_start = static_cast<unsigned int>(std::stoul(value));
                     return std::expected<void, std::string>{};
                 }},
                {"scf_soscf_cycles", [&scf](const std::string &value) -> std::expected<void, std::string>
                 {
                     scf._scf_soscf_cycles = static_cast<unsigned int>(std::stoul(value));
                     return std::expected<void, std::string>{};
                 }},
                {"scf_soscf_diis_tol", [&scf](const std::string &value) -> std::expected<void, std::string>
                 {
                     scf._scf_soscf_diis_tol = std::stod(value);
                     return std::expected<void, std::string>{};
                 }},
                {"scf_soscf_auto_stall", [&scf](const std::string &value) -> std::expected<void, std::string>
                 {
                     scf._scf_soscf_auto_stall = static_cast<unsigned int>(std::stoul(value));
                     return {};
                 }},
                {"scf_soscf_auto_factor", [&scf](const std::string &value) -> std::expected<void, std::string>
                 {
                     const double v = std::stod(value);
                     if (!(v > 0.0) || v > 1.0)
                         return std::unexpected("scf_soscf_auto_factor must be in (0, 1]");
                     scf._scf_soscf_auto_factor = v;
                     return {};
                 }},
                {"scf_soscf_min_iter", [&scf](const std::string &value) -> std::expected<void, std::string>
                 {
                     scf._scf_soscf_min_iter = static_cast<unsigned int>(std::stoul(value));
                     return std::expected<void, std::string>{};
                 }},
                {"mp2_ri_basis", [&mp2](const std::string &value) -> std::expected<void, std::string>
                 {
                     mp2.ri_basis_name = value;
                     return std::expected<void, std::string>{};
                 }},
                {"mp2_ri_basis_path", [&mp2](const std::string &value) -> std::expected<void, std::string>
                 {
                     mp2.ri_basis_path = value;
                     return std::expected<void, std::string>{};
                 }},
                {"mp2_ri_lindep", [&mp2](const std::string &value) -> std::expected<void, std::string>
                 {
                     mp2.ri_lindep = std::stod(value);
                     if (!(mp2.ri_lindep > 0.0))
                         return std::unexpected("mp2_ri_lindep must be positive");
                     return std::expected<void, std::string>{};
                 }},
                {"diis_restart", [&scf](const std::string &value) -> std::expected<void, std::string>
                 {
                     scf._diis_restart_factor = std::stod(value);
                     return std::expected<void, std::string>{};
                 }},
                {"scf_mode", [&scf](const std::string &value) -> std::expected<void, std::string>
                 {
                     auto parsed = map_string_enum<HartreeFock::SCFMode>(value);
                     if (!parsed)
                         return std::unexpected(parsed.error());
                     scf._mode = *parsed;
                     return std::expected<void, std::string>{};
                 }},

                // Active space (CASSCF / RASSCF)
                {"nactele", [&active_space](const std::string &v) -> std::expected<void, std::string>
                 {
                     active_space.nactele = std::stoi(v);
                     return std::expected<void, std::string>{};
                 }},
                {"nactorb", [&active_space](const std::string &v) -> std::expected<void, std::string>
                 {
                     active_space.nactorb = std::stoi(v);
                     return std::expected<void, std::string>{};
                 }},
                {"nroots", [&active_space](const std::string &v) -> std::expected<void, std::string>
                 {
                     active_space.nroots = std::stoi(v);
                     return std::expected<void, std::string>{};
                 }},
                {"nras1", [&active_space](const std::string &v) -> std::expected<void, std::string>
                 {
                     active_space.nras1 = std::stoi(v);
                     return std::expected<void, std::string>{};
                 }},
                {"nras2", [&active_space](const std::string &v) -> std::expected<void, std::string>
                 {
                     active_space.nras2 = std::stoi(v);
                     return std::expected<void, std::string>{};
                 }},
                {"nras3", [&active_space](const std::string &v) -> std::expected<void, std::string>
                 {
                     active_space.nras3 = std::stoi(v);
                     return std::expected<void, std::string>{};
                 }},

                {"max_holes", [&active_space](const std::string &v) -> std::expected<void, std::string>
                 {
                     active_space.max_holes = std::stoi(v);
                     return std::expected<void, std::string>{};
                 }},
                {"max_elec", [&active_space](const std::string &v) -> std::expected<void, std::string>
                 {
                     active_space.max_elec = std::stoi(v);
                     return std::expected<void, std::string>{};
                 }},

                {"mcscf_max_iter", [&active_space](const std::string &v) -> std::expected<void, std::string>
                 {
                     active_space.mcscf_max_iter = static_cast<unsigned int>(std::stoi(v));
                     return std::expected<void, std::string>{};
                 }},
                {"mcscf_micro_per_macro", [&active_space](const std::string &v) -> std::expected<void, std::string>
                 {
                     active_space.mcscf_micro_per_macro = static_cast<unsigned int>(std::stoi(v));
                     return std::expected<void, std::string>{};
                 }},

                {"tol_mcscf_energy", [&active_space](const std::string &v) -> std::expected<void, std::string>
                 {
                     active_space.tol_mcscf_energy = std::stod(v);
                     return std::expected<void, std::string>{};
                 }},
                {"tol_mcscf_grad", [&active_space](const std::string &v) -> std::expected<void, std::string>
                 {
                     active_space.tol_mcscf_grad = std::stod(v);
                     return std::expected<void, std::string>{};
                 }},
                {"mcscf_max_rot", [&active_space](const std::string &v) -> std::expected<void, std::string>
                 {
                     const double parsed = std::stod(v);
                     if (!(parsed > 0.0))
                         return std::unexpected("mcscf_max_rot must be positive");
                     active_space.mcscf_max_rot = parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"mcscf_uphill_max_eh", [&active_space](const std::string &v) -> std::expected<void, std::string>
                 {
                     const double parsed = std::stod(v);
                     if (!(parsed > 0.0))
                         return std::unexpected("mcscf_uphill_max_eh must be positive");
                     active_space.mcscf_uphill_max_eh = parsed;
                     return std::expected<void, std::string>{};
                 }},

                {"ci_max_dim", [&active_space](const std::string &v) -> std::expected<void, std::string>
                 {
                     active_space.ci_max_dim = static_cast<unsigned int>(std::stoi(v));
                     return std::expected<void, std::string>{};
                 }},

                // ── FCIQMC ────────────────────────────────────────────────────
                // Every one of these changes the answer, so every one is
                // reachable. Values are validated here rather than at use, so a
                // bad input fails at parse time with the keyword named.
                {"fciqmc_walkers", [&fciqmc](const std::string &v) -> std::expected<void, std::string>
                 {
                     const double parsed = std::stod(v);
                     if (!(parsed > 0.0))
                         return std::unexpected("fciqmc_walkers must be positive");
                     fciqmc.target_walkers = parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"fciqmc_timestep", [&fciqmc](const std::string &v) -> std::expected<void, std::string>
                 {
                     const double parsed = std::stod(v);
                     if (!(parsed > 0.0))
                         return std::unexpected("fciqmc_timestep must be positive");
                     fciqmc.timestep = parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"fciqmc_shift_damping", [&fciqmc](const std::string &v) -> std::expected<void, std::string>
                 {
                     const double parsed = std::stod(v);
                     if (!(parsed >= 0.0))
                         return std::unexpected("fciqmc_shift_damping must be non-negative");
                     fciqmc.shift_damping = parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"fciqmc_shift_restoring", [&fciqmc](const std::string &v) -> std::expected<void, std::string>
                 {
                     const double parsed = std::stod(v);
                     if (!(parsed >= 0.0))
                         return std::unexpected("fciqmc_shift_restoring must be non-negative");
                     fciqmc.shift_restoring = parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"fciqmc_shift_interval", [&fciqmc](const std::string &v) -> std::expected<void, std::string>
                 {
                     const int parsed = std::stoi(v);
                     if (parsed < 1)
                         return std::unexpected("fciqmc_shift_interval must be at least 1");
                     fciqmc.shift_interval = parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"fciqmc_granularity", [&fciqmc](const std::string &v) -> std::expected<void, std::string>
                 {
                     const double parsed = std::stod(v);
                     if (!(parsed >= 0.0))
                         return std::unexpected("fciqmc_granularity must be non-negative (0 disables discretization)");
                     fciqmc.walker_granularity = parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"fciqmc_initiator", [&fciqmc](const std::string &v) -> std::expected<void, std::string>
                 {
                     const double parsed = std::stod(v);
                     if (!(parsed >= 0.0))
                         return std::unexpected("fciqmc_initiator must be non-negative (0 disables the initiator)");
                     fciqmc.initiator_threshold = parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"fciqmc_equilibration", [&fciqmc](const std::string &v) -> std::expected<void, std::string>
                 {
                     const int parsed = std::stoi(v);
                     if (parsed < 0)
                         return std::unexpected("fciqmc_equilibration must be non-negative");
                     fciqmc.equilibration_steps = parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"fciqmc_steps", [&fciqmc](const std::string &v) -> std::expected<void, std::string>
                 {
                     const int parsed = std::stoi(v);
                     if (parsed < 4)
                         return std::unexpected("fciqmc_steps must be at least 4");
                     fciqmc.sampling_steps = parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"fciqmc_spawn_attempts", [&fciqmc](const std::string &v) -> std::expected<void, std::string>
                 {
                     const int parsed = std::stoi(v);
                     if (parsed < 1)
                         return std::unexpected("fciqmc_spawn_attempts must be at least 1");
                     fciqmc.spawn_attempts = parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"fciqmc_sample_low_weight_parents", [&fciqmc](const std::string &v) -> std::expected<void, std::string>
                 {
                     auto parsed = toBool(v);
                     if (!parsed)
                         return std::unexpected(parsed.error());
                     fciqmc.sample_low_weight_parents = *parsed;
                     return {};
                 }},
                {"fciqmc_profile", [&fciqmc](const std::string &v) -> std::expected<void, std::string>
                 {
                     auto parsed = toBool(v);
                     if (!parsed)
                         return std::unexpected(parsed.error());
                     fciqmc.profile = *parsed;
                     return std::expected<void, std::string>{};
                 }},
                // The seed is an input on purpose: the reproducibility contract
                // (same seed -> same trajectory, bitwise) is worthless if it
                // cannot be set and is not recorded in the output.
                {"fciqmc_seed", [&fciqmc](const std::string &v) -> std::expected<void, std::string>
                 {
                     fciqmc.seed = static_cast<unsigned long long>(std::stoull(v));
                     return std::expected<void, std::string>{};
                 }},
                {"target_irrep", [&active_space](const std::string &v) -> std::expected<void, std::string>
                 {
                     active_space.target_irrep = v;
                     return std::expected<void, std::string>{};
                 }},
                {"fcidump", [&active_space](const std::string &v) -> std::expected<void, std::string>
                 {
                     if (v.empty())
                         return std::unexpected("fcidump requires an output file path");
                     active_space.fcidump_path = v;
                     return std::expected<void, std::string>{};
                 }},

                // MP2 options (RMP2 / UMP2)
                {"mp2_max_cycle", [&mp2](const std::string &v) -> std::expected<void, std::string>
                 {
                     const int parsed = std::stoi(v);
                     if (parsed < 1)
                         return std::unexpected("mp2_max_cycle must be >= 1");
                     mp2.max_cycle = parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"mp2_conv_tol", [&mp2](const std::string &v) -> std::expected<void, std::string>
                 {
                     const double parsed = std::stod(v);
                     if (!(parsed > 0.0))
                         return std::unexpected("mp2_conv_tol must be positive");
                     mp2.conv_tol = parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"mp2_conv_tol_normt", [&mp2](const std::string &v) -> std::expected<void, std::string>
                 {
                     const double parsed = std::stod(v);
                     if (!(parsed > 0.0))
                         return std::unexpected("mp2_conv_tol_normt must be positive");
                     mp2.conv_tol_normt = parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"mp2_diis_space", [&mp2](const std::string &v) -> std::expected<void, std::string>
                 {
                     const int parsed = std::stoi(v);
                     if (parsed < 2)
                         return std::unexpected("mp2_diis_space must be >= 2");
                     mp2.diis_space = parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"mp2_level_shift", [&mp2](const std::string &v) -> std::expected<void, std::string>
                 {
                     mp2.level_shift = std::stod(v);
                     return std::expected<void, std::string>{};
                 }}};

        for (const std::string line : lines)
        {
            std::istringstream _iss(line);
            std::string key, value;

            if (!(_iss >> key))
                continue;

            key = toLower(key);

            // Special case: weights is a space-separated list of doubles
            if (key == "weights")
            {
                active_space.weights.clear();
                double w = 0.0;
                while (_iss >> w)
                    active_space.weights.push_back(w);
                if (active_space.weights.empty())
                    return std::unexpected("weights keyword requires at least one value");
                continue;
            }

            if (key == "core_irrep_counts")
            {
                auto parsed = parse_irrep_count_list(_iss, key);
                if (!parsed)
                    return std::unexpected(std::string("Error parsing scf '") + key + "': " + parsed.error());
                active_space.core_irrep_counts.insert(
                    active_space.core_irrep_counts.end(),
                    parsed->begin(),
                    parsed->end());
                continue;
            }

            if (key == "active_irrep_counts")
            {
                auto parsed = parse_irrep_count_list(_iss, key);
                if (!parsed)
                    return std::unexpected(std::string("Error parsing scf '") + key + "': " + parsed.error());
                active_space.active_irrep_counts.insert(
                    active_space.active_irrep_counts.end(),
                    parsed->begin(),
                    parsed->end());
                continue;
            }

            if (key == "mo_permutation")
            {
                auto parsed = parse_int_list(_iss, key);
                if (!parsed)
                    return std::unexpected(std::string("Error parsing scf '") + key + "': " + parsed.error());
                active_space.mo_permutation = std::move(*parsed);
                continue;
            }

            if (key == "mp2_frozen")
            {
                // Either a single integer (freeze the lowest N occupied orbitals,
                // PySCF shortcut) or a space-separated list of explicit 0-based MO
                // indices to freeze.
                auto parsed = parse_int_list(_iss, key);
                if (!parsed)
                    return std::unexpected(std::string("Error parsing scf '") + key + "': " + parsed.error());
                mp2.frozen = std::move(*parsed);
                continue;
            }

            if (key == "use_diis" || key == "save_checkpoint" ||
                key == "mcscf_debug_numeric_newton" || key == "mcscf_debug_commutator_rhs" ||
                key == "mcscf_accept_uphill" ||
                key == "stability_check" || key == "stability_follow" ||
                key == "mp2_with_t2" || key == "mp2_use_ri" || key == "scf_ri_jk")
            {
                if (!(_iss >> value))
                    return std::unexpected("Missing value for scf keyword: " + key);

                auto parsed = toBool(value);
                if (!parsed)
                    return std::unexpected(std::string("Error parsing scf '") + key + "': " + parsed.error());

                if (key == "use_diis")
                    scf._use_DIIS = *parsed;
                else if (key == "save_checkpoint")
                    scf._save_checkpoint = *parsed;
                else if (key == "mcscf_debug_numeric_newton")
                    active_space.mcscf_debug_numeric_newton = *parsed;
                else if (key == "mcscf_debug_commutator_rhs")
                    active_space.mcscf_debug_commutator_rhs = *parsed;
                else if (key == "mcscf_accept_uphill")
                    active_space.mcscf_accept_uphill = *parsed;
                else if (key == "stability_check")
                    scf._stability_check = *parsed;
                else if (key == "stability_follow")
                    scf._stability_follow = *parsed;
                else if (key == "mp2_use_ri")
                    mp2.use_ri = *parsed;
                else if (key == "scf_ri_jk")
                    scf._ri_jk = *parsed;
                else
                    mp2.with_t2 = *parsed;
                continue;
            }

            if (!(_iss >> value))
            {
                return std::unexpected("Missing value for scf keyword: " + key);
            }

            // Find the (key, value) pair
            if (auto it = _scf_map.find(key); it != _scf_map.end())
            {
                try
                {
                    auto parsed = it->second(value);
                    if (!parsed)
                        return std::unexpected(std::string("Error parsing scf '") + key + "': " + parsed.error());
                }
                catch (const std::exception &e)
                {
                    return std::unexpected(std::string("Error parsing scf '") + key + "': " + e.what());
                }
            }
            else
            {
                return std::unexpected("Unknown scf keyword: " + key);
            }
        }

        return {};
    }

    std::expected<void, std::string> _parse_dft(
        const std::vector<std::string> &lines,
        HartreeFock::OptionsDFT &dft,
        FunctionalResolver resolve_functional)
    {
        const std::unordered_map<std::string, ParseHandler> _dft_map =
            {
                {"grid", [&dft](const std::string &value) -> std::expected<void, std::string>
                 {
                     auto parsed = map_string_enum<HartreeFock::DFTGridQuality>(value);
                     if (!parsed)
                         return std::unexpected(parsed.error());
                     dft._grid = *parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"grid_level", [&dft](const std::string &value) -> std::expected<void, std::string>
                 {
                     auto parsed = map_string_enum<HartreeFock::DFTGridQuality>(value);
                     if (!parsed)
                         return std::unexpected(parsed.error());
                     dft._grid = *parsed;
                     return std::expected<void, std::string>{};
                 }},

                {"grid_angular_points", [&dft](const std::string &value) -> std::expected<void, std::string>
                 {
                     std::size_t consumed = 0;
                     const int points = std::stoi(value, &consumed);
                     if (consumed != value.size() || points < 0 || points > 5810 ||
                         (points > 0 && points < 6))
                         return std::unexpected("grid_angular_points must be 0 (preset) or a supported Lebedev size from 6 to 5810");
                     // The grid builder checks membership in the actual
                     // Lebedev table before allocating grids or starting SCF.
                     dft._grid_angular_points = points;
                     return {};
                 }},

                {"grid_radial_points", [&dft](const std::string &value) -> std::expected<void, std::string>
                 {
                     std::size_t consumed = 0;
                     const int points = std::stoi(value, &consumed);
                     if (consumed != value.size() || points < 0)
                         return std::unexpected("grid_radial_points must be 0 (preset) or a positive shell count");
                     dft._grid_radial_points = points;
                     return {};
                 }},

                {"grid_policy", [&dft](const std::string &value) -> std::expected<void, std::string>
                 {
                     if (value != "legacy" && value != "legacy-no-light-reduction" &&
                         value != "legacy-unpruned-max" && value != "pyscf-nwchem-2.13" &&
                         value != "g4-3-v4" &&
                         // Preserve the archived qualification spelling; the
                         // resolver canonicalizes it to g4-3-v4.
                         value != "g4-3-v4-test-only")
                         return std::unexpected("grid_policy must be legacy, legacy-no-light-reduction, legacy-unpruned-max, pyscf-nwchem-2.13, or g4-3-v4");
                     dft._grid_policy = value;
                     return {};
                 }},
                {"dispersion", [&dft](const std::string &value) -> std::expected<void, std::string>
                 {
                     if (value != "none" && value != "d3bj" && value != "d3zero" &&
                         value != "d3bj-atm" && value != "d3zero-atm" && value != "d4")
                         return std::unexpected("dispersion must be none, d3bj, d3zero, d3bj-atm, d3zero-atm or d4");
                     dft._dispersion = value;
                     return {};
                 }},
                {"dispersion_functional", [&dft](const std::string &value) -> std::expected<void, std::string>
                 {
                     dft._dispersion_functional = value;
                     return {};
                 }},

                {"exchange", [&dft, resolve_functional](const std::string &value) -> std::expected<void, std::string>
                 {
                     auto parsed = map_string_enum<HartreeFock::XCExchangeFunctional>(value);
                     if (parsed)
                     {
                         dft._exchange = *parsed;
                         if (dft._exchange != HartreeFock::XCExchangeFunctional::Custom)
                             dft._exchange_id = 0;
                         return std::expected<void, std::string>{};
                     }

                     auto exchange_id = resolve_libxc_name_or_id(value, "Invalid XC exchange functional :", resolve_functional);
                     if (!exchange_id)
                         return std::unexpected(exchange_id.error());

                     dft._exchange = HartreeFock::XCExchangeFunctional::Custom;
                     dft._exchange_id = *exchange_id;
                     return std::expected<void, std::string>{};
                 }},
                {"correlation", [&dft, resolve_functional](const std::string &value) -> std::expected<void, std::string>
                 {
                     auto parsed = map_string_enum<HartreeFock::XCCorrelationFunctional>(value);
                     if (parsed)
                     {
                         dft._correlation = *parsed;
                         if (dft._correlation != HartreeFock::XCCorrelationFunctional::Custom)
                             dft._correlation_id = 0;
                         return std::expected<void, std::string>{};
                     }

                     auto correlation_id = resolve_libxc_name_or_id(value, "Invalid XC correlation functional :", resolve_functional);
                     if (!correlation_id)
                         return std::unexpected(correlation_id.error());

                     dft._correlation = HartreeFock::XCCorrelationFunctional::Custom;
                     dft._correlation_id = *correlation_id;
                     return std::expected<void, std::string>{};
                 }},
                {"exchange_id", [&dft](const std::string &value) -> std::expected<void, std::string>
                 {
                     dft._exchange = HartreeFock::XCExchangeFunctional::Custom;
                     dft._exchange_id = std::stoi(value);
                     return std::expected<void, std::string>{};
                 }},
                {"correlation_id", [&dft](const std::string &value) -> std::expected<void, std::string>
                 {
                     dft._correlation = HartreeFock::XCCorrelationFunctional::Custom;
                     dft._correlation_id = std::stoi(value);
                     return std::expected<void, std::string>{};
                 }},
                {"lr_nstates", [&dft](const std::string &value) -> std::expected<void, std::string>
                 {
                     dft._lr_nstates = std::stoi(value);
                     if (dft._lr_nstates < 1)
                         return std::unexpected("lr_nstates must be >= 1");
                     return std::expected<void, std::string>{};
                 }},
                {"tddft_nstates", [&dft](const std::string &value) -> std::expected<void, std::string>
                 {
                     dft._lr_nstates = std::stoi(value);
                     if (dft._lr_nstates < 1)
                         return std::unexpected("tddft_nstates must be >= 1");
                     return std::expected<void, std::string>{};
                 }},
                {"nstates", [&dft](const std::string &value) -> std::expected<void, std::string>
                 {
                     dft._lr_nstates = std::stoi(value);
                     if (dft._lr_nstates < 1)
                         return std::unexpected("nstates must be >= 1");
                     return std::expected<void, std::string>{};
                 }},
                {"nroots", [&dft](const std::string &value) -> std::expected<void, std::string>
                 {
                     dft._lr_nstates = std::stoi(value);
                     if (dft._lr_nstates < 1)
                         return std::unexpected("nroots must be >= 1");
                     return std::expected<void, std::string>{};
                 }},
                {"root", [&dft](const std::string &value) -> std::expected<void, std::string>
                 {
                     dft._lr_root = std::stoi(value);
                     if (dft._lr_root < 1)
                         return std::unexpected("root must be >= 1");
                     return std::expected<void, std::string>{};
                 }},
                {"lr_method", [&dft](const std::string &value) -> std::expected<void, std::string>
                 {
                     auto parsed = map_string_enum<HartreeFock::LinearResponseMethod>(value);
                     if (!parsed)
                         return std::unexpected(parsed.error());
                     dft._lr_method = *parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"tddft_method", [&dft](const std::string &value) -> std::expected<void, std::string>
                 {
                     auto parsed = map_string_enum<HartreeFock::LinearResponseMethod>(value);
                     if (!parsed)
                         return std::unexpected(parsed.error());
                     dft._lr_method = *parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"lr_spin", [&dft](const std::string &value) -> std::expected<void, std::string>
                 {
                     auto parsed = map_string_enum<HartreeFock::LinearResponseSpin>(value);
                     if (!parsed)
                         return std::unexpected(parsed.error());
                     dft._lr_spin = *parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"tddft_spin", [&dft](const std::string &value) -> std::expected<void, std::string>
                 {
                     auto parsed = map_string_enum<HartreeFock::LinearResponseSpin>(value);
                     if (!parsed)
                         return std::unexpected(parsed.error());
                     dft._lr_spin = *parsed;
                     return std::expected<void, std::string>{};
                 }}};

        for (const std::string &line : lines)
        {
            std::istringstream _iss(line);
            std::string key, value;

            if (!(_iss >> key >> value))
                return std::unexpected("Missing value for dft keyword: " + key);

            key = toLower(key);

            if (key == "use_sao_blocking" || key == "print_grid_summary" || key == "save_checkpoint")
            {
                auto parsed = toBool(value);
                if (!parsed)
                    return std::unexpected(std::string("Error parsing dft '") + key + "': " + parsed.error());

                if (key == "use_sao_blocking")
                    dft._use_sao_blocking = *parsed;
                else if (key == "print_grid_summary")
                    dft._print_grid_summary = *parsed;
                else
                    dft._save_checkpoint = *parsed;
                continue;
            }

            if (auto it = _dft_map.find(key); it != _dft_map.end())
            {
                try
                {
                    auto parsed = it->second(value);
                    if (!parsed)
                        return std::unexpected(std::string("Error parsing dft '") + key + "': " + parsed.error());
                }
                catch (const std::exception &e)
                {
                    return std::unexpected(std::string("Error parsing dft '") + key + "': " + e.what());
                }
            }
            else
            {
                return std::unexpected("Unknown dft keyword: " + key);
            }
        }

        return {};
    }

    static std::expected<double, std::string> dielectric_from_solvent_name(const std::string &value)
    {
        static const std::unordered_map<std::string, double> _table =
            {
                {"water", 78.3553},
                {"acetonitrile", 35.688},
                {"methanol", 32.613},
                {"ethanol", 24.852},
                {"dmso", 46.826},
                {"dimethylsulfoxide", 46.826},
                {"dichloromethane", 8.93},
                {"methylenechloride", 8.93},
                {"chloroform", 4.7113},
                {"thf", 7.4257},
                {"tetrahydrofuran", 7.4257},
                {"toluene", 2.3741},
                {"benzene", 2.2706},
                {"hexane", 1.8819}};

        return lookup_enum(_table, value, "Unknown PCM solvent: ");
    }

    std::expected<void, std::string> _parse_pcm(
        const std::vector<std::string> &lines,
        HartreeFock::OptionsSolvation &solvation)
    {
        const std::unordered_map<std::string, ParseHandler> _pcm_map =
            {
                {"model", [&solvation](const std::string &value) -> std::expected<void, std::string>
                 {
                     auto parsed = map_string_enum<HartreeFock::SolvationModel>(value);
                     if (!parsed)
                         return std::unexpected(parsed.error());
                     solvation._model = *parsed;
                     return {};
                 }},
                {"dielectric", [&solvation](const std::string &value) -> std::expected<void, std::string>
                 {
                     solvation._dielectric = std::stod(value);
                     return {};
                 }},
                {"epsilon", [&solvation](const std::string &value) -> std::expected<void, std::string>
                 {
                     solvation._dielectric = std::stod(value);
                     return {};
                 }},
                {"eps", [&solvation](const std::string &value) -> std::expected<void, std::string>
                 {
                     solvation._dielectric = std::stod(value);
                     return {};
                 }},
                {"cavity_scale", [&solvation](const std::string &value) -> std::expected<void, std::string>
                 {
                     solvation._cavity_scale = std::stod(value);
                     return {};
                 }},
                {"surface_points", [&solvation](const std::string &value) -> std::expected<void, std::string>
                 {
                     solvation._surface_points_per_atom = std::stoi(value);
                     return {};
                 }},
                {"surface_points_per_atom", [&solvation](const std::string &value) -> std::expected<void, std::string>
                 {
                     solvation._surface_points_per_atom = std::stoi(value);
                     return {};
                 }},
                {"solvent", [&solvation](const std::string &value) -> std::expected<void, std::string>
                 {
                     const std::string lowered = toLower(value);
                     auto dielectric = dielectric_from_solvent_name(lowered);
                     if (!dielectric)
                         return std::unexpected(dielectric.error());
                     solvation._solvent = lowered;
                     solvation._dielectric = *dielectric;
                     return {};
                 }}};

        for (const std::string &line : lines)
        {
            std::istringstream _iss(line);
            std::string key, value;

            if (!(_iss >> key >> value))
                return std::unexpected("Missing value for pcm keyword: " + key);

            key = toLower(key);

            if (auto it = _pcm_map.find(key); it != _pcm_map.end())
            {
                try
                {
                    auto parsed = it->second(value);
                    if (!parsed)
                        return std::unexpected(std::string("Error parsing pcm '") + key + "': " + parsed.error());
                }
                catch (const std::exception &e)
                {
                    return std::unexpected(std::string("Error parsing pcm '") + key + "': " + e.what());
                }
            }
            else
            {
                return std::unexpected("Unknown pcm keyword: " + key);
            }
        }

        return {};
    }

    template <>
    std::expected<HartreeFock::Units, std::string>
    map_string_enum<HartreeFock::Units>(const std::string &value)
    {
        static const std::unordered_map<std::string, HartreeFock::Units> _table =
            {
                // All possible combinations
                {"angstrom", HartreeFock::Units::Angstrom},
                {"bohr", HartreeFock::Units::Bohr}};

        return lookup_enum(_table, value, "Invalid Units : ");
    }

    template <>
    std::expected<HartreeFock::CoordType, std::string>
    map_string_enum<HartreeFock::CoordType>(const std::string &value)
    {
        static const std::unordered_map<std::string, HartreeFock::CoordType> _table =
            {
                // All possible combinations
                {"cartesian", HartreeFock::CoordType::Cartesian},
                {"zmatrix", HartreeFock::CoordType::ZMatrix},
                {"internal", HartreeFock::CoordType::ZMatrix}};

        return lookup_enum(_table, value, "Invalid CoordType : ");
    }

    std::expected<void, std::string> _parse_geom(const std::vector<std::string> &lines, HartreeFock::OptionsGeometry &geom, HartreeFock::OptCoords &opt_coords, double &imag_follow_step, double &geomopt_grad_tol, Eigen::Vector3d &electric_field)
    {
        // (key, value) pairs
        const std::unordered_map<std::string, ParseHandler> _geom_map =
            {
                {"coord_type", [&geom](const std::string &value) -> std::expected<void, std::string>
                 {
                     auto parsed = map_string_enum<HartreeFock::CoordType>(value);
                     if (!parsed)
                         return std::unexpected(parsed.error());
                     geom._type = *parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"coord_units", [&geom](const std::string &value) -> std::expected<void, std::string>
                 {
                     auto parsed = map_string_enum<HartreeFock::Units>(value);
                     if (!parsed)
                         return std::unexpected(parsed.error());
                     geom._units = *parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"opt_coords", [&opt_coords](const std::string &value) -> std::expected<void, std::string>
                 {
                     auto parsed = map_string_enum<HartreeFock::OptCoords>(value);
                     if (!parsed)
                         return std::unexpected(parsed.error());
                     opt_coords = *parsed;
                     return std::expected<void, std::string>{};
                 }},
                {"hessian", [&geom](const std::string &value) -> std::expected<void, std::string>
                 {
                     using M = HartreeFock::OptionsGeometry::HessianMethod;
                     if (value == "auto")
                         geom._hessian = M::Auto;
                     else if (value == "analytic")
                         geom._hessian = M::Analytic;
                     else if (value == "numerical" || value == "semi-numerical")
                         geom._hessian = M::Numerical;
                     else
                         return std::unexpected("hessian must be auto, analytic or numerical, got: " + value);
                     return std::expected<void, std::string>{};
                 }},
                {"imag_follow_step", [&imag_follow_step](const std::string &value) -> std::expected<void, std::string>
                 {
                     imag_follow_step = std::stod(value);
                     return std::expected<void, std::string>{};
                 }},
                // Max |dE/dx| (Ha/Bohr) at which geometry optimization stops.
                {"geomopt_grad_tol", [&geomopt_grad_tol](const std::string &value) -> std::expected<void, std::string>
                 {
                     double tol = 0.0;
                     try { tol = std::stod(value); }
                     catch (const std::exception &) { return std::unexpected("geomopt_grad_tol must be a number, got: " + value); }
                     if (!std::isfinite(tol) || tol <= 0.0)
                         return std::unexpected("geomopt_grad_tol must be a positive number (Ha/Bohr), got: " + value);
                     geomopt_grad_tol = tol;
                     return std::expected<void, std::string>{};
                 }}};

        for (const std::string line : lines)
        {
            std::istringstream _iss(line);
            std::string key, value;

            if (!(_iss >> key >> value))
            {
                return std::unexpected("Missing value for geom keyword: " + key);
            }

            key = toLower(key);

            if (key == "use_symm")
            {
                auto parsed = toBool(value);
                if (!parsed)
                    return std::unexpected(std::string("Error parsing geom '") + key + "': " + parsed.error());
                geom._use_symm = *parsed;
                continue;
            }

            // electric_field Fx Fy Fz: uniform field in atomic units, input frame.
            if (key == "electric_field")
            {
                std::string fy, fz, extra;
                if (!(_iss >> fy >> fz) || (_iss >> extra))
                    return std::unexpected("electric_field needs exactly three numbers (Fx Fy Fz, atomic units)");
                try
                {
                    electric_field = {std::stod(value), std::stod(fy), std::stod(fz)};
                }
                catch (const std::exception &)
                {
                    return std::unexpected("electric_field components must be numbers, got: " + value + " " + fy + " " + fz);
                }
                if (!electric_field.allFinite())
                    return std::unexpected("electric_field components must be finite");
                continue;
            }

            // Find the (key, value) pair
            if (auto it = _geom_map.find(key); it != _geom_map.end())
            {
                try
                {
                    auto parsed = it->second(value);
                    if (!parsed)
                        return std::unexpected(std::string("Error parsing geom '") + key + "': " + parsed.error());
                }
                catch (const std::exception &e)
                {
                    return std::unexpected(std::string("Error parsing geom '") + key + "': " + e.what());
                }
            }
            else
            {
                return std::unexpected("Unknown geom keyword: " + key);
            }
        }

        return {};
    }

    static std::expected<void, std::string> validate_requested_methods(
        const HartreeFock::Calculator &calculator)
    {
        if (calculator._molecule.has_electric_field())
        {
            // The field term has no nuclear gradient yet (it needs dipole
            // derivative integrals), and a full restart reuses the checkpoint's
            // H_core, which carries whatever field it was written with.
            if (calculator._calculation != HartreeFock::CalculationType::SinglePoint)
                return std::unexpected(
                    "electric_field is currently available only for single-point energies; "
                    "gradients, geometry optimization and frequencies in a field are not implemented.");
            if (calculator._scf._guess == HartreeFock::SCFGuess::ReadFull)
                return std::unexpected(
                    "electric_field cannot be combined with guess full (the checkpoint's core "
                    "Hamiltonian would be reused); use guess density.");
            if (calculator._bsse._enabled)
                return std::unexpected("electric_field is not supported with counterpoise (bsse).");
        }

        if (calculator._output._polarizability)
        {
            // docs/IR_RAMAN_SPECTRA.md: SCF (CPHF, step 2) and KS (CPKS, step 3)
            // single points; double hybrids are refused in planck-dft.
            if (calculator._calculation != HartreeFock::CalculationType::SinglePoint)
                return std::unexpected("polarizability is currently available only for single-point calculations.");
            if (calculator._scf._scf == HartreeFock::SCFType::ROHF)
                return std::unexpected("polarizability is not supported for ROHF (no ROHF orbital Hessian).");
            if (calculator._solvation._model != HartreeFock::SolvationModel::None)
                return std::unexpected("polarizability is not supported with PCM (the CPHF operator has no PCM response).");
        }

        if (calculator._output._laser_wavelength_nm > 0.0 && !calculator._output._polarizability &&
            !calculator._output._raman)
            return std::unexpected("laser_wavelength applies to polarizability or raman; set one of them.");

        if (calculator._output._raman)
        {
            // docs/IR_RAMAN_SPECTRA.md step 5: the static α (CPHF/CPKS) at every
            // displaced geometry of a frequency run, so its refusals apply.
            if (calculator._calculation != HartreeFock::CalculationType::Frequency &&
                calculator._calculation != HartreeFock::CalculationType::GeomOptFrequency)
                return std::unexpected("raman needs calculation frequency (or geomoptfreq).");
            if (calculator._scf._scf == HartreeFock::SCFType::ROHF)
                return std::unexpected("raman is not supported for ROHF (no ROHF orbital Hessian for the polarizability).");
            if (calculator._solvation._model != HartreeFock::SolvationModel::None)
                return std::unexpected("raman is not supported with PCM (the CPHF operator has no PCM response).");
            if (calculator._correlation != HartreeFock::PostHF::None)
                return std::unexpected("raman is available for HF and KS references only (a correlated "
                                       "polarizability is not implemented).");
        }

        if ((calculator._correlation == HartreeFock::PostHF::RCCGEN ||
             calculator._correlation == HartreeFock::PostHF::UCCGEN) &&
            calculator._calculation != HartreeFock::CalculationType::SinglePoint)
        {
            return std::unexpected(
                "Generated coupled cluster (ccsd(t), uccsd(t), cc2-cc6, ucc2-ucc6 and their "
                "spelled forms) is currently available only for single-point calculations; "
                "choose calculation_type sp.");
        }

        if (calculator._scf._scf == HartreeFock::SCFType::ROHF &&
            (calculator._correlation == HartreeFock::PostHF::RMP2 ||
             calculator._correlation == HartreeFock::PostHF::UMP2) &&
            calculator._calculation != HartreeFock::CalculationType::SinglePoint)
        {
            // ROMP2 gradients need a three-block ROHF CPHF solver
            // (docs/ROHF_CORRELATION_SCOPE.md, not in scope).
            return std::unexpected(
                "ROHF-MP2 is currently available only for single-point energies; "
                "ROHF-MP2 gradients are not implemented.");
        }

        if (calculator._correlation == HartreeFock::PostHF::FCI &&
            calculator._calculation != HartreeFock::CalculationType::SinglePoint)
        {
            return std::unexpected(
                "FCI is currently available only for single-point calculations; "
                "choose calculation_type sp or remove correlation fci.");
        }

        if (calculator._solvation._model != HartreeFock::SolvationModel::None)
        {
            // Analytic PCM gradients (docs/PCM_GEOMETRY.md step 4) drive
            // geometry optimization and frequencies; every inner loop rebuilds
            // the cavity at its geometry (step 5). Imaginary-mode following
            // is not gated yet.
            if (calculator._calculation == HartreeFock::CalculationType::ImaginaryFollow)
            {
                return std::unexpected(
                    "PCM is not yet supported with imaginary-mode following.");
            }

            if (calculator._correlation != HartreeFock::PostHF::None)
            {
                return std::unexpected(
                    "PCM is currently available only for SCF/DFT references without post-HF correlation.");
            }

            if (calculator._scf._scf == HartreeFock::SCFType::ROHF)
                return std::unexpected("PCM is not implemented for ROHF references");

            if (calculator._solvation._dielectric <= 1.0)
                return std::unexpected("PCM dielectric must be greater than 1.0");

            if (calculator._solvation._surface_points_per_atom < 6)
                return std::unexpected("PCM surface_points_per_atom must be at least 6");

            if (calculator._solvation._cavity_scale <= 0.0)
                return std::unexpected("PCM cavity_scale must be positive");
        }

        return {};
    }

    // ── Constraint section parser ─────────────────────────────────────────────
    //
    // Accepted line formats (all indices are 1-based):
    //   b  i  j           — fix bond between atoms i and j
    //   a  i  j  k        — fix angle at atoms i-j-k (j is the vertex)
    //   d  i  j  k  l     — fix dihedral i-j-k-l
    //   f  i              — freeze atom i (all three Cartesian DOFs)
    //
    // Lines starting with '#' and blank lines are ignored.
    std::expected<void, std::string>
    _parse_constraints(const std::vector<std::string> &lines,
                       std::vector<HartreeFock::GeomConstraint> &constraints)
    {
        for (const auto &raw : lines)
        {
            // Strip leading/trailing whitespace and skip blank/comment lines
            std::string line = raw;
            if (auto pos = line.find('#'); pos != std::string::npos)
                line = line.substr(0, pos);
            // trim
            std::size_t s = line.find_first_not_of(" \t\r\n");
            if (s == std::string::npos)
                continue;
            line = line.substr(s);
            std::size_t e = line.find_last_not_of(" \t\r\n");
            if (e != std::string::npos)
                line = line.substr(0, e + 1);
            if (line.empty())
                continue;

            std::istringstream iss(line);
            std::string key;
            iss >> key;
            if (key.empty())
                continue;
            char kind = static_cast<char>(std::tolower(static_cast<unsigned char>(key[0])));

            HartreeFock::GeomConstraint con;
            con.atoms = {-1, -1, -1, -1};

            if (kind == 'b')
            {
                con.type = HartreeFock::GeomConstraint::Type::Bond;
                if (!(iss >> con.atoms[0] >> con.atoms[1]))
                    return std::unexpected("Constraint 'b' requires two atom indices: " + line);
            }
            else if (kind == 'a')
            {
                con.type = HartreeFock::GeomConstraint::Type::Angle;
                if (!(iss >> con.atoms[0] >> con.atoms[1] >> con.atoms[2]))
                    return std::unexpected("Constraint 'a' requires three atom indices: " + line);
            }
            else if (kind == 'd')
            {
                con.type = HartreeFock::GeomConstraint::Type::Dihedral;
                if (!(iss >> con.atoms[0] >> con.atoms[1] >> con.atoms[2] >> con.atoms[3]))
                    return std::unexpected("Constraint 'd' requires four atom indices: " + line);
            }
            else if (kind == 'f')
            {
                con.type = HartreeFock::GeomConstraint::Type::FrozenAtom;
                if (!(iss >> con.atoms[0]))
                    return std::unexpected("Constraint 'f' requires one atom index: " + line);
            }
            else
            {
                return std::unexpected("Unknown constraint type '" + key + "': " + line);
            }

            constraints.push_back(con);
        }
        return {};
    }

    // Parse the optional %begin_bsse section for counterpoise / BSSE corrections.
    //
    //   fragment      1 2 3      — 1-based atom indices forming a fragment
    //   fragment      4 5 6      — a second fragment (exactly two required)
    //   charge        0 0        — optional per-fragment charges
    //   multiplicity  1 1        — optional per-fragment multiplicities
    //
    // Atom indices are stored 0-based. Validation that the fragments partition
    // the molecule is deferred to parse_input (where natoms is known).
    // Parse the optional %begin_esp section: explicit points at which to report
    // the molecular electrostatic potential.
    //
    //   units   bohr|angstrom   — units of the point coordinates (default bohr)
    //   point   x y z           — one evaluation point, repeatable
    //
    // Points are stored in Bohr. Deliberately explicit rather than generated:
    // this section exists to validate the ESP itself against an external code
    // (docs/ESP_CHARGES.md, section 1), which requires naming the points. Grid
    // generation for CHELPG/RESP is a separate concern.
    std::expected<void, std::string>
    _parse_esp(const std::vector<std::string> &lines, HartreeFock::OptionsESP &esp)
    {
        esp._enabled = true;
        double scale = 1.0; // input already in Bohr unless 'units angstrom'

        for (const auto &raw : lines)
        {
            const std::string line = strip_inline_comment(raw);
            if (line.empty())
                continue;

            std::istringstream iss(line);
            std::string key;
            iss >> key;
            const std::string lkey = toLower(key);

            if (lkey == "units")
            {
                std::string value;
                if (!(iss >> value))
                    return std::unexpected("esp: 'units' needs a value (bohr or angstrom): " + line);
                const std::string lvalue = toLower(value);
                if (lvalue == "bohr" || lvalue == "au")
                    scale = 1.0;
                else if (lvalue == "angstrom" || lvalue == "ang")
                    scale = ANGSTROM_TO_BOHR;
                else
                    return std::unexpected("esp: unknown units '" + value + "' (expected bohr or angstrom)");

                if (!esp._points.empty())
                    return std::unexpected(
                        "esp: 'units' must appear before any 'point' line, otherwise "
                        "earlier points would silently carry different units");
            }
            else if (lkey == "point")
            {
                double x, y, z;
                if (!(iss >> x >> y >> z))
                    return std::unexpected("esp: 'point' needs three coordinates: " + line);
                esp._points.emplace_back(x * scale, y * scale, z * scale);
            }
            else if (lkey == "grid")
            {
                std::string value;
                if (!(iss >> value))
                    return std::unexpected(
                        "esp: 'grid' needs a value (chelpg, connolly or none): " + line);
                const std::string lvalue = toLower(value);
                if (lvalue == "chelpg")
                    esp._grid = HartreeFock::OptionsESP::Grid::CHELPG;
                else if (lvalue == "connolly" || lvalue == "mk" || lvalue == "merz-kollman")
                    esp._grid = HartreeFock::OptionsESP::Grid::Connolly;
                else if (lvalue == "none")
                    esp._grid = HartreeFock::OptionsESP::Grid::None;
                else
                    return std::unexpected(
                        "esp: unknown grid '" + value + "' (expected chelpg, connolly or none)");
            }
            else if (lkey == "grid_spacing" || lkey == "grid_headspace" || lkey == "radius_scale")
            {
                double v;
                if (!(iss >> v))
                    return std::unexpected("esp: '" + lkey + "' needs a numeric value: " + line);
                if (v <= 0.0)
                    return std::unexpected("esp: '" + lkey + "' must be positive: " + line);

                if (lkey == "grid_spacing")
                    esp._grid_spacing = v;
                else if (lkey == "grid_headspace")
                    esp._grid_headspace = v;
                else
                    esp._radius_scale = v;
            }
            else if (lkey == "resp" || lkey == "resp_exempt_hydrogen" ||
                     lkey == "include_reaction_field")
            {
                std::string value;
                if (!(iss >> value))
                    return std::unexpected("esp: '" + lkey + "' needs a boolean value: " + line);
                auto parsed = toBool(value);
                if (!parsed)
                    return std::unexpected("esp: '" + lkey + "': " + parsed.error());

                if (lkey == "resp")
                    esp._resp = *parsed;
                else if (lkey == "resp_exempt_hydrogen")
                    esp._resp_exempt_hydrogen = *parsed;
                else
                    esp._include_reaction_field = *parsed;
            }
            else if (lkey == "resp_strength" || lkey == "resp_tightness")
            {
                double v;
                if (!(iss >> v))
                    return std::unexpected("esp: '" + lkey + "' needs a numeric value: " + line);
                if (lkey == "resp_strength" && v < 0.0)
                    return std::unexpected("esp: 'resp_strength' must not be negative: " + line);
                if (lkey == "resp_tightness" && v <= 0.0)
                    return std::unexpected("esp: 'resp_tightness' must be positive: " + line);

                if (lkey == "resp_strength")
                    esp._resp_strength = v;
                else
                    esp._resp_tightness = v;
            }
            else if (lkey == "equivalent")
            {
                // 1-based atom indices, stored 0-based, matching the `fragment`
                // convention in the bsse section. Range validation is deferred
                // to parse_input, where natoms is known.
                std::vector<std::size_t> group;
                int idx;
                while (iss >> idx)
                {
                    if (idx < 1)
                        return std::unexpected(
                            "esp: 'equivalent' atom indices are 1-based and must be >= 1: " + line);
                    group.push_back(static_cast<std::size_t>(idx - 1));
                }
                if (group.size() < 2)
                    return std::unexpected(
                        "esp: 'equivalent' needs at least two atom indices: " + line);
                esp._resp_equivalence.push_back(std::move(group));
            }
            else if (lkey == "points_per_shell")
            {
                int v;
                if (!(iss >> v))
                    return std::unexpected("esp: 'points_per_shell' needs an integer value: " + line);
                if (v <= 0)
                    return std::unexpected("esp: 'points_per_shell' must be positive: " + line);
                esp._points_per_shell = v;
            }
            else if (lkey == "shell_scales")
            {
                std::vector<double> scales;
                double v;
                while (iss >> v)
                {
                    if (v <= 0.0)
                        return std::unexpected("esp: 'shell_scales' entries must be positive: " + line);
                    scales.push_back(v);
                }
                if (scales.empty())
                    return std::unexpected("esp: 'shell_scales' needs at least one value: " + line);
                esp._shell_scales = std::move(scales);
            }
            else
            {
                return std::unexpected("esp: unknown keyword '" + key + "': " + line);
            }
        }

        // Explicit points and a generated grid are mutually exclusive: honouring
        // both would silently mix a diagnostic point list into a charge fit.
        if (esp.wants_grid() && !esp._points.empty())
            return std::unexpected(
                "esp: 'grid' and explicit 'point' lines are mutually exclusive "
                "-- use one or the other");

        if (!esp.wants_grid() && esp._points.empty())
            return std::unexpected(
                "esp: section declared but no 'point' lines and no 'grid' given");

        return std::expected<void, std::string>{};
    }

    std::expected<void, std::string>
    _parse_bsse(const std::vector<std::string> &lines, HartreeFock::OptionsBSSE &bsse)
    {
        bsse._enabled = true;

        for (const auto &raw : lines)
        {
            const std::string line = strip_inline_comment(raw);
            if (line.empty())
                continue;

            std::istringstream iss(line);
            std::string key;
            iss >> key;
            const std::string lkey = toLower(key);

            if (lkey == "fragment")
            {
                std::vector<int> atoms;
                int idx;
                while (iss >> idx)
                {
                    if (idx < 1)
                        return std::unexpected("bsse: fragment atom indices are 1-based and must be >= 1: " + line);
                    atoms.push_back(idx - 1); // store 0-based
                }
                if (atoms.empty())
                    return std::unexpected("bsse: 'fragment' needs at least one atom index: " + line);
                bsse._fragments.push_back(std::move(atoms));
            }
            else if (lkey == "charge")
            {
                int c;
                while (iss >> c)
                    bsse._charges.push_back(c);
            }
            else if (lkey == "multiplicity")
            {
                int m;
                while (iss >> m)
                {
                    if (m < 1)
                        return std::unexpected("bsse: multiplicity must be >= 1: " + line);
                    bsse._multiplicities.push_back(m);
                }
            }
            else
            {
                return std::unexpected("bsse: unknown keyword '" + key + "': " + line);
            }
        }

        if (bsse._fragments.size() != 2)
            return std::unexpected("bsse: exactly two 'fragment' lines are required (dimer counterpoise); got " +
                                   std::to_string(bsse._fragments.size()));

        if (!bsse._charges.empty() && bsse._charges.size() != bsse._fragments.size())
            return std::unexpected("bsse: 'charge' must list one value per fragment (" +
                                   std::to_string(bsse._fragments.size()) + ")");
        if (!bsse._multiplicities.empty() && bsse._multiplicities.size() != bsse._fragments.size())
            return std::unexpected("bsse: 'multiplicity' must list one value per fragment (" +
                                   std::to_string(bsse._fragments.size()) + ")");

        return {};
    }

    // Convert a Z-matrix row to Cartesian given already-placed atoms.
    // Uses the standard NeRF / Natural Extension Reference Frame algorithm.
    static Eigen::Vector3d zmat_to_cart(
        const Eigen::MatrixXd &xyz, // Nx3, rows already filled
        int ia, double r,           // bond to atom ia, length r
        int ib, double theta,       // angle at ia, referencing ib (radians)
        int ic, double phi)         // dihedral about ia-ib axis, referencing ic (radians)
    {
        Eigen::Vector3d A = xyz.row(ia);
        Eigen::Vector3d B = xyz.row(ib);
        Eigen::Vector3d C = xyz.row(ic);

        // Unit vectors
        Eigen::Vector3d bc = (A - B).normalized();
        Eigen::Vector3d n = (B - C).cross(bc).normalized();
        Eigen::Vector3d m = n.cross(bc);

        // New atom position in local frame
        double cos_t = std::cos(theta);
        double sin_t = std::sin(theta);
        double cos_p = std::cos(phi);
        double sin_p = std::sin(phi);

        return A + r * (-cos_t * bc + sin_t * (cos_p * m + sin_p * n));
    }

    std::expected<void, std::string> _parse_zmatrix_coords(
        const std::vector<std::string> &lines, HartreeFock::Molecule &molecule)
    {
        // lines[0] = natoms, lines[1] = charge multiplicity, lines[2..] = Z-matrix rows
        std::istringstream iss0(lines[0]);
        if (!(iss0 >> molecule.natoms))
            return std::unexpected("Malformed header line: " + lines[0]);

        std::istringstream iss1(lines[1]);
        if (!(iss1 >> molecule.charge >> molecule.multiplicity))
            return std::unexpected("Malformed charge/multiplicity line: " + lines[1]);

        if (molecule.natoms != (lines.size() - 2))
            return std::unexpected("Not enough Z-matrix lines: expected " +
                                   std::to_string(molecule.natoms) + ", got " + std::to_string(lines.size() - 2));

        molecule.atomic_numbers.resize(molecule.natoms);
        molecule.atomic_masses.resize(molecule.natoms);
        molecule.is_ghost.assign(molecule.natoms, false);
        molecule.coordinates.resize(molecule.natoms, 3);
        molecule.standard.resize(molecule.natoms, 3);
        molecule._coordinates.resize(molecule.natoms, 3);
        molecule._standard.resize(molecule.natoms, 3);
        molecule.standard_is_angstrom = false;
        molecule._standard_is_bohr = false;
        molecule.coordinates.setZero();

        const double deg2rad = std::numbers::pi / 180.0;

        for (std::size_t i = 0; i < molecule.natoms; i++)
        {
            std::istringstream iss(lines[i + 2]);
            std::string sym;
            if (!(iss >> sym))
                return std::unexpected("Invalid Z-matrix line: " + lines[i + 2]);

            // Strip any ghost decoration (Gh(O) / @O / O:) before element lookup.
            const auto token = parse_atom_token(sym);

            const auto el = element_from_symbol(token.symbol);
            if (!el)
                return std::unexpected(el.error());
            molecule.atomic_numbers[i] = el->Z;
            molecule.atomic_masses[i] = el->mass;
            molecule.is_ghost[i] = token.is_ghost;

            if (i == 0)
            {
                // Atom 1: origin
                molecule.coordinates.row(i).setZero();
            }
            else if (i == 1)
            {
                // Atom 2: along +z from atom 1
                int ia;
                double r;
                if (!(iss >> ia >> r))
                    return std::unexpected("Atom 2 Z-matrix line needs: sym i1 r");
                ia--;
                molecule.coordinates(i, 0) = 0.0;
                molecule.coordinates(i, 1) = 0.0;
                molecule.coordinates(i, 2) = r;
            }
            else if (i == 2)
            {
                // Atom 3: in xz-plane
                int ia, ib;
                double r, theta;
                if (!(iss >> ia >> r >> ib >> theta))
                    return std::unexpected("Atom 3 Z-matrix line needs: sym i1 r i2 angle");
                ia--;
                ib--;
                theta *= deg2rad;

                Eigen::Vector3d A = molecule.coordinates.row(ia);
                Eigen::Vector3d B = molecule.coordinates.row(ib);
                Eigen::Vector3d AB = (B - A).normalized();

                // Pick a perpendicular in the xz-plane
                Eigen::Vector3d perp(-AB(2), 0.0, AB(0));
                if (perp.norm() < 1e-10)
                    perp = Eigen::Vector3d(0.0, 1.0, 0.0);
                perp.normalize();

                Eigen::Vector3d pos = A + r * (std::cos(std::numbers::pi - theta) * AB.normalized() +
                                               std::sin(std::numbers::pi - theta) * perp);
                molecule.coordinates.row(i) = pos.transpose();
            }
            else
            {
                // General atom: bond, angle, dihedral
                int ia, ib, ic;
                double r, theta, phi;
                if (!(iss >> ia >> r >> ib >> theta >> ic >> phi))
                    return std::unexpected("Z-matrix line " + std::to_string(i + 1) +
                                           " needs: sym i1 r i2 angle i3 dihedral");
                ia--;
                ib--;
                ic--;
                theta *= deg2rad;
                phi *= deg2rad;

                Eigen::Vector3d pos = zmat_to_cart(molecule.coordinates, ia, r, ib, theta, ic, phi);
                molecule.coordinates.row(i) = pos.transpose();
            }
        }

        return {};
    }

    std::expected<void, std::string> _parse_coords(const std::vector<std::string> &lines, HartreeFock::Molecule &molecule,
                                                   HartreeFock::CoordType coord_type)
    {
        if (coord_type == HartreeFock::CoordType::ZMatrix)
            return _parse_zmatrix_coords(lines, molecule);

        // Parse first two lines separately
        std::istringstream _iss0(lines[0]);
        if (!(_iss0 >> molecule.natoms))
        {
            return std::unexpected("Malformed header line: " + lines[0]);
        }

        std::istringstream _iss1(lines[1]);
        if (!(_iss1 >> molecule.charge >> molecule.multiplicity))
        {
            return std::unexpected("Malformed charge/multiplicity line: " + lines[1]);
        }

        // Check if input is consistent
        if (molecule.natoms != (lines.size() - 2))
        {
            return std::unexpected("Not enough coordinate lines: expected " + std::to_string(molecule.natoms) + ", got " + std::to_string(lines.size() - 2));
        }

        molecule.atomic_numbers.resize(molecule.natoms);
        molecule.atomic_masses.resize(molecule.natoms);
        molecule.is_ghost.assign(molecule.natoms, false);

        molecule.coordinates.resize(molecule.natoms, 3);
        molecule.standard.resize(molecule.natoms, 3);

        molecule._coordinates.resize(molecule.natoms, 3);
        molecule._standard.resize(molecule.natoms, 3);
        molecule.standard_is_angstrom = false;
        molecule._standard_is_bohr = false;

        // Temporary variables
        std::string _atom;
        double _x, _y, _z;

        for (std::size_t i = 0; i < molecule.natoms; i++)
        {
            std::istringstream _iss(lines[i + 2]);

            // Check if valid
            if (!(_iss >> _atom >> _x >> _y >> _z))
            {
                return std::unexpected("Invalid coordinate line: " + lines[i + 2]);
            }

            // Strip any ghost decoration (Gh(O) / @O / O:) before element lookup.
            const auto token = parse_atom_token(_atom);

            // Check if element is supported
            const auto element = element_from_symbol(token.symbol);
            if (!element)
                return std::unexpected(element.error());
            molecule.atomic_numbers[i] = element->Z;
            molecule.atomic_masses[i] = element->mass;
            molecule.is_ghost[i] = token.is_ghost;

            molecule.coordinates(i, 0) = _x;
            molecule.coordinates(i, 1) = _y;
            molecule.coordinates(i, 2) = _z;
        }

        return {};
    }

    std::expected<void, std::string> parse_input(std::ifstream &input, HartreeFock::Calculator &calculator, FunctionalResolver resolve_functional)
    {
        if (!input)
        {
            return std::unexpected("Failed to open the input file");
        }

        // Split into [control, scf, geom, coord] sections
        auto _sections_map = _split_into_sections(input);

        // Propogate error if splitting fails
        if (!_sections_map)
        {
            return std::unexpected(_sections_map.error());
        }

        // Extract sections
        const auto &_sections = _sections_map.value();

        // control
        if (auto it = _sections.find("control"); it != _sections.end())
        {
            if (auto res = _parse_control(it->second, calculator._calculation, calculator._basis, calculator._output); !res)
                return std::unexpected(res.error());
        }
        else
        {
            return std::unexpected("Missing control section");
        }

        // scf
        if (auto it = _sections.find("scf"); it != _sections.end())
        {
            if (auto res = _parse_scf(it->second, calculator._scf, calculator._correlation, calculator._integral, calculator._active_space, calculator._mp2, calculator._fciqmc); !res)
                return std::unexpected(res.error());
        }
        else
        {
            return std::unexpected("Missing scf section");
        }

        // dft (optional)
        if (auto it = _sections.find("dft"); it != _sections.end())
        {
            calculator._is_dft = true; // a %begin_dft section declares a DFT run
            if (auto res = _parse_dft(it->second, calculator._dft, resolve_functional); !res)
                return std::unexpected(res.error());
        }

        // pcm (optional)
        if (auto it = _sections.find("pcm"); it != _sections.end())
        {
            if (auto res = _parse_pcm(it->second, calculator._solvation); !res)
                return std::unexpected(res.error());
        }

        // geom
        if (auto it = _sections.find("geom"); it != _sections.end())
        {
            if (auto res = _parse_geom(it->second, calculator._geometry, calculator._opt_coords, calculator._imag_follow_step, calculator._geomopt_grad_tol, calculator._molecule._electric_field); !res)
                return std::unexpected(res.error());
        }
        else
        {
            return std::unexpected("Missing geom section");
        }

        // coords
        if (auto it = _sections.find("coords"); it != _sections.end())
        {
            if (auto res = _parse_coords(it->second, calculator._molecule, calculator._geometry._type); !res)
                return std::unexpected(res.error());
        }
        else
        {
            return std::unexpected("Missing coords section");
        }

        // constraints (optional)
        if (auto it = _sections.find("constraints"); it != _sections.end())
        {
            if (auto res = _parse_constraints(it->second, calculator._constraints); !res)
                return std::unexpected(res.error());
        }

        // esp point list (optional)
        if (auto it = _sections.find("esp"); it != _sections.end())
        {
            if (auto res = _parse_esp(it->second, calculator._esp); !res)
                return std::unexpected(res.error());

            // Range-check the equivalence groups now that natoms is known. The
            // parser stores them 0-based but reports 1-based, matching the
            // indices the user typed.
            const std::size_t natoms = calculator._molecule.natoms;
            for (const auto &group : calculator._esp._resp_equivalence)
                for (std::size_t a : group)
                    if (a >= natoms)
                        return std::unexpected(
                            "esp: 'equivalent' names atom " + std::to_string(a + 1) +
                            ", which is out of range (1.." + std::to_string(natoms) + ")");
        }

        // bsse / counterpoise (optional)
        if (auto it = _sections.find("bsse"); it != _sections.end())
        {
            if (auto res = _parse_bsse(it->second, calculator._bsse); !res)
                return std::unexpected(res.error());

            // Validate that the fragments partition the molecule: every atom in
            // exactly one fragment, all indices in range. natoms is known now.
            const int natoms = static_cast<int>(calculator._molecule.natoms);
            std::vector<int> assigned(static_cast<std::size_t>(natoms), 0);
            for (const auto &frag : calculator._bsse._fragments)
            {
                for (int a : frag)
                {
                    if (a < 0 || a >= natoms)
                        return std::unexpected("bsse: fragment atom index " + std::to_string(a + 1) +
                                               " is out of range (1.." + std::to_string(natoms) + ")");
                    if (assigned[static_cast<std::size_t>(a)]++)
                        return std::unexpected("bsse: atom " + std::to_string(a + 1) +
                                               " appears in more than one fragment");
                }
            }
            for (int a = 0; a < natoms; ++a)
                if (!assigned[static_cast<std::size_t>(a)])
                    return std::unexpected("bsse: atom " + std::to_string(a + 1) +
                                           " is not assigned to any fragment");
        }

        if (auto res = validate_requested_methods(calculator); !res)
            return std::unexpected(res.error());

        return {};
    }
} // namespace HartreeFock::IO

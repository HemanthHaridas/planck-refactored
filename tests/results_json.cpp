// The results JSON contract (io/results_json.h, docs/RESULTS_SCHEMA.md, B8):
// the non-finite policy, the identity block, string escaping and the failure
// record. The regression runner parses every json_checks case strictly, which
// covers the syntax of real records; this covers what real runs rarely emit.
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>

#include "io/results_json.h"

namespace
{
    int failures = 0;

    void expect(bool ok, const std::string &what)
    {
        if (!ok)
            ++failures, std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }

    std::string read(const std::filesystem::path &p)
    {
        std::ifstream in(p);
        std::stringstream s;
        s << in.rdbuf();
        return s.str();
    }

    bool has(const std::string &text, const std::string &needle) { return text.find(needle) != std::string::npos; }
} // namespace

int main()
{
    namespace IO = HartreeFock::IO;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const auto dir = std::filesystem::temp_directory_path();

    // 1. The non-finite policy: null, never a bare nan/inf token.
    expect(IO::json_number(nan) == "null", "json_number(NaN) is null");
    expect(IO::json_number(inf) == "null" && IO::json_number(-inf) == "null", "json_number(±Inf) is null");
    // Round trip: 17 significant digits give back the same double.
    for (const double v : {-74.123456789012345, 1.0 / 3.0, 6.02214076e23, -1e-300, 0.1})
        expect(std::stod(IO::json_number(v)) == v, "json_number round-trips " + IO::json_number(v));

    // 2. A record with non-finite results and a correlated energy.
    HartreeFock::Calculator calc;
    calc._calculation = HartreeFock::CalculationType::Gradient;
    calc._scf._scf = HartreeFock::SCFType::ROHF;
    calc._correlation = HartreeFock::PostHF::RMP2;
    calc._basis._basis_name = "6-31g*";
    calc._molecule._point_group = "C2v";
    calc._results.total_energy = nan;
    calc._results.have_correlated_total_energy = true;
    calc._results.correlated_total_energy = -1.0;
    calc._results.correlation_energy = -inf;
    calc._results.gradient = Eigen::MatrixXd::Constant(1, 3, inf);
    const auto path = dir / "planck_results_json_test.json";
    expect(IO::dump_results_json(calc, path.string(), "hartree-fock").has_value(), "dump_results_json writes");
    const std::string text = read(path);
    for (const char *bad : {"nan", "inf", "NaN", "Infinity"})
        expect(!has(text, bad), std::string("no bare ") + bad + " in the record");
    expect(has(text, "\"schema_version\": 1,"), "schema_version 1");
    expect(has(text, "\"status\": \"ok\""), "status ok");
    expect(has(text, "\"program\": \"hartree-fock\""), "program");
    expect(has(text, "\"calculation\": \"gradient\""), "calculation token");
    expect(has(text, "\"reference\": \"rohf\""), "reference token");
    expect(has(text, "\"method\": \"rmp2\""), "method token");
    expect(has(text, "\"basis\": \"6-31g*\""), "basis");
    expect(has(text, "\"basis_type\": \"cartesian\""), "basis_type");
    expect(has(text, "\"point_group\": \"C2v\","), "point_group");
    expect(has(text, "\"scf_converged\": false"), "scf_converged false when not converged");
    expect(has(text, "\"correlation_energy\": null"), "a non-finite correlation energy is null");
    expect(has(text, "\"gradient\": [[null,null,null]]"), "a non-finite gradient is null element-wise");
    for (const char *absent : {"fciqmc_shift", "fciqmc_projected", "excited_states", "cc_dipole_au"})
        expect(!has(text, absent), std::string(absent) + " absent when not computed");

    // 2b. The slice-2 results, when computed.
    calc._results.fciqmc_shift = {{-1.5, nan, false}};
    calc._results.excited_states = {{0.25, 0.5, Eigen::Vector3d(0.0, 0.0, 1.0)}};
    calc._results.cc_dipole = Eigen::Vector3d(0.0, 0.0, -0.5);
    expect(IO::dump_results_json(calc, path.string(), "hartree-fock").has_value(), "dump_results_json writes (2b)");
    const std::string more = read(path);
    expect(has(more, "\"fciqmc_shift\": {\"energy\": -1.5, \"error\": null, \"plateau\": false}"),
           "FCIQMC estimate with a non-finite error");
    expect(!has(more, "fciqmc_projected"), "a suppressed projected energy is absent");
    expect(has(more, "{\"excitation_energy\": 0.25, \"oscillator_strength\": 0.5, \"transition_dipole_au\": [0,0,1]}"),
           "excited state");
    expect(has(more, "\"cc_dipole_au\": [0,0,-0.5]"), "CC dipole");

    // 2c. The derived fields: the gradient's max |component| and rms, the
    // polarizability's isotropic value and anisotropy.
    calc._results.gradient.resize(2, 3);
    calc._results.gradient << 3.0, -4.0, 0.0, 0.0, 0.0, 0.0;
    calc._results.polarizability = Eigen::Vector3d(1.0, 2.0, 3.0).asDiagonal();
    calc._results.polarizability(0, 1) = calc._results.polarizability(1, 0) = 0.5;
    calc._results.have_polarizability = true;
    expect(IO::dump_results_json(calc, path.string(), "hartree-fock").has_value(), "dump_results_json writes (2c)");
    const std::string derived = read(path);
    const auto field = [&](const std::string &key) {
        const auto at = derived.find("\"" + key + "\": ");
        return at == std::string::npos ? nan : std::stod(derived.substr(at + key.size() + 4));
    };
    expect(field("gradient_max") == 4.0, "gradient_max is the largest |component|");
    expect(std::abs(field("gradient_rms") - std::sqrt(25.0 / 6.0)) < 1e-15, "gradient_rms over all components");
    expect(field("polarizability_isotropic_au") == 2.0, "isotropic polarizability is trace / 3");
    // 0.5 [(1-2)^2 + (2-3)^2 + (3-1)^2 + 6 (0.5^2)] = 3.75
    expect(std::abs(field("polarizability_anisotropy_au") - std::sqrt(3.75)) < 1e-15, "polarizability anisotropy");
    calc._results.gradient.resize(0, 3);
    calc._results.have_polarizability = false;

    // 3. planck-dft names the functional and the KS reference.
    calc._scf._scf = HartreeFock::SCFType::UHF;
    calc._dft._exchange = HartreeFock::XCExchangeFunctional::B3LYP;
    expect(IO::dump_results_json(calc, path.string(), "planck-dft").has_value(), "dump_results_json writes (dft)");
    const std::string dft = read(path);
    expect(has(dft, "\"reference\": \"uks\""), "UKS reference");
    expect(has(dft, "\"functional\": {\"exchange\": \"b3lyp\""), "functional block");
    expect(!has(dft, "\"method\":"), "planck-dft has no method field");

    // 4. The failure record escapes its error text.
    const auto fail_path = dir / "planck_results_json_failure.json";
    expect(IO::dump_failure_json(fail_path.string(), "hartree-fock", 1, "Method : \"x\"\\y\nz").has_value(),
           "dump_failure_json writes");
    const std::string fail = read(fail_path);
    expect(has(fail, "\"status\": \"failed\""), "failure status");
    expect(has(fail, "\"exit_code\": 1"), "failure exit code");
    expect(has(fail, R"("error": "Method : \"x\"\\y\nz")"), "error text escaped");

    // 5. The guard: a failure record unless the run finished.
    std::filesystem::remove(fail_path);
    {
        IO::FailureRecord record(fail_path.string(), "planck-dft");
        HartreeFock::Logger::ScopedSilence quiet;
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "Input Error :", "Failed to open input file");
    }
    const std::string guarded = read(fail_path);
    expect(has(guarded, "\"status\": \"failed\"") && has(guarded, "Input Error : Failed to open input file"),
           "an exit without results leaves a failure record with the last error");
    std::filesystem::remove(fail_path);
    {
        IO::FailureRecord record(fail_path.string(), "planck-dft");
        (void)record.exit(0);
    }
    expect(!std::filesystem::exists(fail_path), "a successful exit leaves no failure record");

    std::filesystem::remove(path);
    std::printf(failures == 0 ? "PASS: results_json\n" : "FAIL: results_json\n");
    return failures == 0 ? 0 : 1;
}

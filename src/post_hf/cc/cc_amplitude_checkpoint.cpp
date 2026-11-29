#include "post_hf/cc/cc_amplitude_checkpoint.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <format>

#include <Eigen/Dense>

namespace HartreeFock::Correlation::CC
{
    namespace
    {
        constexpr char CCAMP_MAGIC[8] = {'P', 'L', 'N', 'K', 'C', 'C', 'A', '\0'};
        // U0/U1: version 3 adds n_by_rank (the by_rank tensor count,
        // independent of max_rank -- what makes a sectors-only, empty-
        // by_rank amplitude set like UCC's representable at all) and UCC's
        // four occupation counts, both always-present. See the header's own
        // layout comment for the full field list and the version-2 default
        // for n_by_rank (that file's own max_rank, not 0 -- see there for
        // why 0 would be a correctness regression on existing files).
        // Version 4 appends an optional λ block (docs/CC_LAMBDA_SCOPE.md, 3c).
        constexpr std::uint32_t CCAMP_VERSION = 4;
        constexpr std::uint32_t MAX_TAG_BYTES = 4096;
        constexpr std::uint32_t MAX_SECTORS = 1u << 20; // generous; real counts are floor(n/2)
        // A single rank tensor is o^r v^r doubles; cap the per-rank element count
        // so a corrupt `count` can't drive an unbounded allocation. 2^40 doubles
        // (8 TiB) is far past any real CC tensor and still rejects garbage.
        constexpr std::uint64_t MAX_TENSOR_ELEMENTS = (std::uint64_t{1} << 40);

        std::expected<void, std::string> read_exact(
            std::istream &in, char *data, std::size_t bytes, std::string_view label)
        {
            in.read(data, static_cast<std::streamsize>(bytes));
            if (!in)
                return std::unexpected(std::format(".ccamp truncated while reading {}", label));
            return {};
        }

        void write_string(std::ostream &out, const std::string &s)
        {
            const std::uint32_t len = static_cast<std::uint32_t>(s.size());
            out.write(reinterpret_cast<const char *>(&len), 4);
            out.write(s.data(), len);
        }

        std::expected<std::string, std::string> read_string(std::istream &in, std::string_view label)
        {
            std::uint32_t len = 0;
            if (auto r = read_exact(in, reinterpret_cast<char *>(&len), 4, label); !r)
                return std::unexpected(r.error());
            if (len > MAX_TAG_BYTES)
                return std::unexpected(std::format(".ccamp {} length {} exceeds limit {}", label, len, MAX_TAG_BYTES));
            std::string s(len, '\0');
            if (len > 0)
                if (auto r = read_exact(in, s.data(), len, label); !r)
                    return std::unexpected(r.error());
            return s;
        }

        // C0: the tensor body (order + dims + count + data) is byte-identical
        // between a `by_rank` entry and a `sectors` entry -- one codec, two
        // callers, so the two paths cannot silently drift apart.
        void write_tensor(std::ostream &out, const TensorND &t)
        {
            const std::int32_t order = static_cast<std::int32_t>(t.dims.size());
            out.write(reinterpret_cast<const char *>(&order), 4);
            for (int d : t.dims)
            {
                const std::int32_t di = d;
                out.write(reinterpret_cast<const char *>(&di), 4);
            }
            const std::uint64_t count = t.data.size();
            out.write(reinterpret_cast<const char *>(&count), 8);
            out.write(reinterpret_cast<const char *>(t.data.data()),
                      static_cast<std::streamsize>(count * sizeof(double)));
        }

        std::expected<TensorND, std::string> read_tensor(
            std::istream &in, std::string_view label, int max_rank)
        {
            std::int32_t order = 0;
            if (auto r = read_exact(in, reinterpret_cast<char *>(&order), 4,
                                    std::format("{} order", label)); !r)
                return std::unexpected(r.error());
            if (order < 0 || order > 2 * max_rank)
                return std::unexpected(std::format(
                    "load_cc_amplitudes: {} order {} is invalid.", label, order));

            std::vector<int> dims(static_cast<std::size_t>(order));
            std::uint64_t expected = order == 0 ? 0 : 1;
            for (std::int32_t d = 0; d < order; ++d)
            {
                std::int32_t di = 0;
                if (auto r = read_exact(in, reinterpret_cast<char *>(&di), 4,
                                        std::format("{} dim", label)); !r)
                    return std::unexpected(r.error());
                if (di < 0)
                    return std::unexpected(std::format(
                        "load_cc_amplitudes: {} has negative dim {}.", label, di));
                dims[static_cast<std::size_t>(d)] = di;
                if (di != 0 && expected > MAX_TENSOR_ELEMENTS / static_cast<std::uint64_t>(di))
                    return std::unexpected(std::format(
                        "load_cc_amplitudes: {} element count overflows.", label));
                expected *= static_cast<std::uint64_t>(di);
            }

            std::uint64_t count = 0;
            if (auto r = read_exact(in, reinterpret_cast<char *>(&count), 8,
                                    std::format("{} count", label)); !r)
                return std::unexpected(r.error());
            if (count != expected)
                return std::unexpected(std::format(
                    "load_cc_amplitudes: {} count {} disagrees with dims product {}.",
                    label, count, expected));
            if (count > MAX_TENSOR_ELEMENTS)
                return std::unexpected(std::format(
                    "load_cc_amplitudes: {} count {} exceeds limit.", label, count));

            TensorND tensor(dims, 0.0);
            if (count > 0)
                if (auto r = read_exact(in, reinterpret_cast<char *>(tensor.data.data()),
                                        static_cast<std::size_t>(count) * sizeof(double),
                                        std::format("{} data", label)); !r)
                    return std::unexpected(r.error());
            return tensor;
        }

        void write_matrix(std::ostream &out, const Eigen::MatrixXd &m)
        {
            const std::int64_t rows = m.rows(), cols = m.cols();
            out.write(reinterpret_cast<const char *>(&rows), 8);
            out.write(reinterpret_cast<const char *>(&cols), 8);
            out.write(reinterpret_cast<const char *>(m.data()),
                      static_cast<std::streamsize>(m.size() * sizeof(double)));
        }

        std::expected<Eigen::MatrixXd, std::string> read_matrix(std::istream &in)
        {
            std::int64_t rows = 0, cols = 0;
            if (auto r = read_exact(in, reinterpret_cast<char *>(&rows), 8, "orbital rows"); !r)
                return std::unexpected(r.error());
            if (auto r = read_exact(in, reinterpret_cast<char *>(&cols), 8, "orbital cols"); !r)
                return std::unexpected(r.error());
            if (rows < 0 || cols < 0 || rows > (1 << 20) || cols > (1 << 20))
                return std::unexpected("load_cc_amplitudes: orbital matrix shape is invalid.");
            Eigen::MatrixXd m(rows, cols);
            if (auto r = read_exact(in, reinterpret_cast<char *>(m.data()),
                                    static_cast<std::size_t>(m.size()) * sizeof(double), "orbitals"); !r)
                return std::unexpected(r.error());
            return m;
        }

        // new[.., j, ..] = Σ_i M(i, j) old[.., i, ..] along `axis` (row-major).
        void contract_axis(TensorND &t, int axis, const Eigen::MatrixXd &M)
        {
            std::size_t pre = 1, post = 1;
            for (int k = 0; k < axis; ++k)
                pre *= static_cast<std::size_t>(t.dims[k]);
            for (std::size_t k = axis + 1; k < t.dims.size(); ++k)
                post *= static_cast<std::size_t>(t.dims[k]);
            const Eigen::Index n = t.dims[axis];
            using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
            for (std::size_t p = 0; p < pre; ++p)
            {
                Eigen::Map<RowMat> block(t.data.data() + p * n * post, n, static_cast<Eigen::Index>(post));
                block = (M.transpose() * block).eval();
            }
        }

        void write_sectors(std::ostream &out, const ArbitraryOrderRCCAmplitudes &a)
        {
            const std::int32_t n_sectors = static_cast<std::int32_t>(a.sectors.size());
            out.write(reinterpret_cast<const char *>(&n_sectors), 4);
            for (const auto &[key, tensor] : a.sectors)
            {
                const std::int32_t rank_i32 = key.first;
                out.write(reinterpret_cast<const char *>(&rank_i32), 4);
                write_string(out, key.second);
                write_tensor(out, tensor);
            }
        }

        std::expected<void, std::string> read_sectors(
            std::istream &in, ArbitraryOrderRCCAmplitudes &a, int max_rank, std::string_view label)
        {
            std::int32_t n_sectors = 0;
            if (auto r = read_exact(in, reinterpret_cast<char *>(&n_sectors), 4,
                                    std::format("{} n_sectors", label)); !r)
                return r;
            if (n_sectors < 0 || static_cast<std::uint32_t>(n_sectors) > MAX_SECTORS)
                return std::unexpected(std::format(
                    "load_cc_amplitudes: {} n_sectors {} is invalid.", label, n_sectors));
            a.sectors.reserve(static_cast<std::size_t>(n_sectors));
            for (int s = 0; s < n_sectors; ++s)
            {
                std::int32_t excitation_rank = 0;
                if (auto r = read_exact(in, reinterpret_cast<char *>(&excitation_rank), 4,
                                        std::format("{} sector {} rank", label, s)); !r)
                    return r;
                auto tag = read_string(in, std::format("{} sector {} tag", label, s));
                if (!tag)
                    return std::unexpected(tag.error());
                auto tensor = read_tensor(
                    in, std::format("{} sector ({},{})", label, excitation_rank, *tag), max_rank);
                if (!tensor)
                    return std::unexpected(tensor.error());
                a.sectors.push_back({{excitation_rank, std::move(*tag)}, std::move(*tensor)});
            }
            return {};
        }
    } // namespace

    std::expected<void, std::string> save_cc_amplitudes(
        const std::string &path,
        const ArbitraryOrderRCCAmplitudes &amplitudes,
        const CCAmplitudeCheckpointMeta &meta,
        const ArbitraryOrderRCCAmplitudes *lambdas)
    {
        // U0/U1: a UCC amplitude set has an empty by_rank by construction
        // (prepare_generated_ucc_state -- "No amplitudes at all: by_rank
        // stays empty... the sectors are filled by ensure_amplitude_sectors")
        // and carries its real data entirely in `sectors`. Rejecting on
        // by_rank alone made that shape indistinguishable from a genuinely
        // empty call; the file is meaningless only when BOTH are empty.
        if (amplitudes.by_rank.empty() && amplitudes.sectors.empty())
            return std::unexpected("save_cc_amplitudes: amplitudes are empty.");
        if (meta.max_rank < 1)
            return std::unexpected("save_cc_amplitudes: meta.max_rank must be at least 1.");

        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out)
            return std::unexpected(std::format("save_cc_amplitudes: cannot open '{}' for writing.", path));

        if (amplitudes.sectors.size() > MAX_SECTORS ||
            (lambdas && lambdas->sectors.size() > MAX_SECTORS))
            return std::unexpected(std::format(
                "save_cc_amplitudes: more than {} sectors.", MAX_SECTORS));
        if (lambdas && lambdas->by_rank.size() > static_cast<std::size_t>(meta.max_rank))
            return std::unexpected("save_cc_amplitudes: λ has more ranks than max_rank.");

        out.write(CCAMP_MAGIC, 8);
        out.write(reinterpret_cast<const char *>(&CCAMP_VERSION), 4);
        const std::int32_t max_rank_i32 = meta.max_rank;
        out.write(reinterpret_cast<const char *>(&max_rank_i32), 4);
        write_string(out, meta.method);
        write_string(out, meta.basis_name);
        out.write(reinterpret_cast<const char *>(&meta.n_occ), 8);
        out.write(reinterpret_cast<const char *>(&meta.n_virt), 8);
        const std::uint8_t reference_type_u8 = static_cast<std::uint8_t>(meta.reference_type);
        out.write(reinterpret_cast<const char *>(&reference_type_u8), 1);

        // U0/U1: n_by_rank is the actual by_rank tensor count, independent
        // of max_rank -- this is what makes an empty by_rank (UCC's shape)
        // distinguishable from "max_rank tensors were written". Every RCC
        // caller has n_by_rank == max_rank by construction; a UCC caller
        // legitimately writes n_by_rank == 0.
        const std::int32_t n_by_rank = static_cast<std::int32_t>(amplitudes.by_rank.size());
        out.write(reinterpret_cast<const char *>(&n_by_rank), 4);
        out.write(reinterpret_cast<const char *>(&meta.n_occ_alpha), 8);
        out.write(reinterpret_cast<const char *>(&meta.n_occ_beta), 8);
        out.write(reinterpret_cast<const char *>(&meta.n_virt_alpha), 8);
        out.write(reinterpret_cast<const char *>(&meta.n_virt_beta), 8);

        for (const TensorND &t : amplitudes.by_rank)
            write_tensor(out, t);

        // C0: the higher Sz sectors, keyed by (excitation_rank, tag).
        write_sectors(out, amplitudes);

        // Version 4: λ, valid only for the t above. A file without λ writes
        // 0, so rewriting t always drops a λ solved at older t.
        const std::int32_t n_orbital_sets = static_cast<std::int32_t>(meta.mo_coefficients.size());
        out.write(reinterpret_cast<const char *>(&n_orbital_sets), 4);
        for (const auto &C : meta.mo_coefficients)
            write_matrix(out, C);

        const std::int32_t has_lambda = lambdas ? 1 : 0;
        out.write(reinterpret_cast<const char *>(&has_lambda), 4);
        if (lambdas)
        {
            const std::int32_t n_lambda_by_rank = static_cast<std::int32_t>(lambdas->by_rank.size());
            out.write(reinterpret_cast<const char *>(&n_lambda_by_rank), 4);
            for (const TensorND &t : lambdas->by_rank)
                write_tensor(out, t);
            write_sectors(out, *lambdas);
        }

        if (!out)
            return std::unexpected(std::format("save_cc_amplitudes: write to '{}' failed.", path));
        return {};
    }

    std::expected<CCAmplitudeCheckpoint, std::string> load_cc_amplitudes(
        const std::string &path)
    {
        std::ifstream in(path, std::ios::binary);
        if (!in)
            return std::unexpected(std::format("load_cc_amplitudes: cannot open '{}'.", path));

        char magic[8];
        if (auto r = read_exact(in, magic, 8, "magic"); !r)
            return std::unexpected(r.error());
        if (std::memcmp(magic, CCAMP_MAGIC, 8) != 0)
            return std::unexpected("load_cc_amplitudes: bad magic (not a .ccamp file).");

        std::uint32_t version = 0;
        if (auto r = read_exact(in, reinterpret_cast<char *>(&version), 4, "version"); !r)
            return std::unexpected(r.error());
        // U0/U1: every version from 1 through CCAMP_VERSION is a valid,
        // supported read -- not just 1 and the current version. Missed this
        // on the first pass of this exact change: `version != 1 &&
        // version != CCAMP_VERSION` rejected version 2 outright the moment
        // CCAMP_VERSION became 3, which is precisely the "do not skip the
        // version-2 compatibility branch" trap this format's own history
        // warns about. Caught by testing the old (pre-this-change) binary's
        // own version-2 output against the new reader, not by re-reading
        // the diff.
        if (version < 1 || version > CCAMP_VERSION)
            return std::unexpected(std::format(
                "load_cc_amplitudes: version {} unsupported (expected 1..{}).", version, CCAMP_VERSION));

        CCAmplitudeCheckpoint chk;
        std::int32_t max_rank = 0;
        if (auto r = read_exact(in, reinterpret_cast<char *>(&max_rank), 4, "max_rank"); !r)
            return std::unexpected(r.error());
        if (max_rank < 1)
            return std::unexpected(std::format("load_cc_amplitudes: max_rank {} is invalid.", max_rank));
        chk.meta.max_rank = max_rank;

        auto method = read_string(in, "method tag");
        if (!method)
            return std::unexpected(method.error());
        chk.meta.method = std::move(*method);

        auto basis = read_string(in, "basis name");
        if (!basis)
            return std::unexpected(basis.error());
        chk.meta.basis_name = std::move(*basis);

        if (auto r = read_exact(in, reinterpret_cast<char *>(&chk.meta.n_occ), 8, "n_occ"); !r)
            return std::unexpected(r.error());
        if (auto r = read_exact(in, reinterpret_cast<char *>(&chk.meta.n_virt), 8, "n_virt"); !r)
            return std::unexpected(r.error());

        // C4: version 1 never wrote this byte -- it only ever wrote RHF
        // amplitudes, so that is the correct default rather than an error.
        if (version >= 2)
        {
            std::uint8_t reference_type_u8 = 0;
            if (auto r = read_exact(in, reinterpret_cast<char *>(&reference_type_u8), 1,
                                    "reference_type"); !r)
                return std::unexpected(r.error());
            if (reference_type_u8 > static_cast<std::uint8_t>(CCReferenceType::UHF))
                return std::unexpected(std::format(
                    "load_cc_amplitudes: reference_type {} is invalid.", reference_type_u8));
            chk.meta.reference_type = static_cast<CCReferenceType>(reference_type_u8);
        }
        else
        {
            chk.meta.reference_type = CCReferenceType::RHF;
        }

        // U0/U1: n_by_rank + the four UHF counts, present from version 3
        // onward. Versions 1 and 2 never wrote n_by_rank because every file
        // they ever produced satisfied n_by_rank == max_rank by construction
        // (RCC-only; UCC's empty-by_rank shape did not exist yet) -- so
        // defaulting to max_rank here is not a guess, it is reconstructing
        // exactly the invariant those writers upheld. Defaulting to 0
        // instead would silently discard every existing version-1/2
        // sidecar's by_rank data on the next load, since the read loop
        // below is driven by n_by_rank, not max_rank.
        std::int32_t n_by_rank = max_rank;
        if (version >= 3)
        {
            if (auto r = read_exact(in, reinterpret_cast<char *>(&n_by_rank), 4, "n_by_rank"); !r)
                return std::unexpected(r.error());
            if (n_by_rank < 0 || n_by_rank > max_rank)
                return std::unexpected(std::format(
                    "load_cc_amplitudes: n_by_rank {} is invalid for max_rank {}.",
                    n_by_rank, max_rank));
            if (auto r = read_exact(in, reinterpret_cast<char *>(&chk.meta.n_occ_alpha), 8,
                                    "n_occ_alpha"); !r)
                return std::unexpected(r.error());
            if (auto r = read_exact(in, reinterpret_cast<char *>(&chk.meta.n_occ_beta), 8,
                                    "n_occ_beta"); !r)
                return std::unexpected(r.error());
            if (auto r = read_exact(in, reinterpret_cast<char *>(&chk.meta.n_virt_alpha), 8,
                                    "n_virt_alpha"); !r)
                return std::unexpected(r.error());
            if (auto r = read_exact(in, reinterpret_cast<char *>(&chk.meta.n_virt_beta), 8,
                                    "n_virt_beta"); !r)
                return std::unexpected(r.error());
        }

        chk.amplitudes.by_rank.reserve(static_cast<std::size_t>(n_by_rank));
        for (int rank = 1; rank <= n_by_rank; ++rank)
        {
            auto tensor = read_tensor(in, std::format("rank-{}", rank), max_rank);
            if (!tensor)
                return std::unexpected(tensor.error());
            chk.amplitudes.by_rank.push_back(std::move(*tensor));
        }

        // C0: the higher Sz sectors, present from version 2 onward. A
        // version-1 file (or a version-2 file with no sectors) ends here --
        // reading `n_sectors` then hits EOF cleanly, which is "zero sectors",
        // not an error. `peek()` distinguishes a real end-of-stream from a
        // genuine truncation partway through the field: if the stream is NOT
        // at EOF, whatever bytes are there must parse as a valid n_sectors,
        // so a truncated version-2 sector block still errors as truncation
        // rather than silently reading as zero sectors.
        if (version >= 4 || in.peek() != std::char_traits<char>::eof())
            if (auto r = read_sectors(in, chk.amplitudes, max_rank, "t"); !r)
                return std::unexpected(r.error());

        // Version 4: the optional λ block. Versions 1-3 carry no λ.
        if (version >= 4)
        {
            std::int32_t n_orbital_sets = 0;
            if (auto r = read_exact(in, reinterpret_cast<char *>(&n_orbital_sets), 4, "n_orbital_sets"); !r)
                return std::unexpected(r.error());
            if (n_orbital_sets < 0 || n_orbital_sets > 2)
                return std::unexpected(std::format(
                    "load_cc_amplitudes: n_orbital_sets {} is invalid.", n_orbital_sets));
            for (int s = 0; s < n_orbital_sets; ++s)
            {
                auto C = read_matrix(in);
                if (!C)
                    return std::unexpected(C.error());
                chk.meta.mo_coefficients.push_back(std::move(*C));
            }

            std::int32_t has_lambda = 0;
            if (auto r = read_exact(in, reinterpret_cast<char *>(&has_lambda), 4, "has_lambda"); !r)
                return std::unexpected(r.error());
            if (has_lambda != 0 && has_lambda != 1)
                return std::unexpected(std::format(
                    "load_cc_amplitudes: has_lambda {} is invalid.", has_lambda));
            if (has_lambda == 1)
            {
                ArbitraryOrderRCCAmplitudes lam;
                std::int32_t n_lambda_by_rank = 0;
                if (auto r = read_exact(in, reinterpret_cast<char *>(&n_lambda_by_rank), 4,
                                        "λ n_by_rank"); !r)
                    return std::unexpected(r.error());
                if (n_lambda_by_rank < 0 || n_lambda_by_rank > max_rank)
                    return std::unexpected(std::format(
                        "load_cc_amplitudes: λ n_by_rank {} is invalid for max_rank {}.",
                        n_lambda_by_rank, max_rank));
                for (int rank = 1; rank <= n_lambda_by_rank; ++rank)
                {
                    auto tensor = read_tensor(in, std::format("λ rank-{}", rank), max_rank);
                    if (!tensor)
                        return std::unexpected(tensor.error());
                    lam.by_rank.push_back(std::move(*tensor));
                }
                if (auto r = read_sectors(in, lam, max_rank, "λ"); !r)
                    return std::unexpected(r.error());
                chk.lambdas = std::move(lam);
            }
        }

        return chk;
    }

    std::expected<void, std::string> align_checkpoint_to_orbitals(
        CCAmplitudeCheckpoint &checkpoint,
        const std::vector<Eigen::MatrixXd> &mo_coefficients,
        const Eigen::MatrixXd &overlap,
        const std::vector<int> &n_occ)
    {
        const auto &stored = checkpoint.meta.mo_coefficients;
        if (stored.empty())
            return {};
        if (stored.size() != mo_coefficients.size() || n_occ.size() != stored.size())
            return std::unexpected("stored and current orbital sets differ in number");

        // Per spin: U_oo, U_vv. Each must be orthogonal, or the spaces moved.
        std::vector<Eigen::MatrixXd> U_occ, U_vir;
        for (std::size_t s = 0; s < stored.size(); ++s)
        {
            const Eigen::MatrixXd &Cs = stored[s], &Cn = mo_coefficients[s];
            if (Cs.rows() != overlap.rows() || Cn.rows() != overlap.rows() || Cs.cols() != Cn.cols())
                return std::unexpected("stored orbitals do not match the current basis");
            const Eigen::MatrixXd U = Cs.transpose() * overlap * Cn;
            const int no = n_occ[s], nv = static_cast<int>(U.cols()) - no;
            U_occ.push_back(U.topLeftCorner(no, no));
            U_vir.push_back(U.bottomRightCorner(nv, nv));
            for (const Eigen::MatrixXd *B : {&U_occ.back(), &U_vir.back()})
                if ((B->transpose() * *B - Eigen::MatrixXd::Identity(B->cols(), B->cols()))
                        .cwiseAbs().maxCoeff() > 1e-6)
                    return std::unexpected("the stored occupied or virtual space is not the current one");
        }

        const bool ucc = stored.size() == 2;
        auto rotate = [&](TensorND &t, const std::string &tag)
        {
            const int order = static_cast<int>(t.dims.size()), rank = order / 2;
            for (int k = 0; k < order; ++k)
            {
                const int s = ucc && k < static_cast<int>(tag.size()) && tag[k] == 'b' ? 1 : 0;
                contract_axis(t, k, k < rank ? U_occ[s] : U_vir[s]);
            }
        };
        auto rotate_set = [&](ArbitraryOrderRCCAmplitudes &a)
        {
            for (auto &t : a.by_rank)
                rotate(t, "");
            for (auto &[key, t] : a.sectors)
                rotate(t, key.second);
        };
        rotate_set(checkpoint.amplitudes);
        if (checkpoint.lambdas)
            rotate_set(*checkpoint.lambdas);
        return {};
    }
} // namespace HartreeFock::Correlation::CC

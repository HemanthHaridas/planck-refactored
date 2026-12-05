// Probe the same generated resource getters and license verifier as production.
#include <iostream>
#include <string_view>

#include <planck/config/basis.h>
#include <planck/config/cache_path.h>
#include <planck/config/license_path.h>
#include "lookup/loader/license.h"

int main(int argc, char **argv)
{
    try
    {
        const auto license = HartreeFock::Loader::get_license_path();
        if (argc == 2 && std::string_view(argv[1]) == "--verify-license")
        {
            const auto result = HartreeFock::Loader::load_and_verify_license(license);
            if (!result)
            {
                std::cerr << result.error() << '\n';
                return 1;
            }
            std::cout << "License signature and expiry verified\n";
            return 0;
        }
        std::cout << get_basis_path() << '\n' << license << '\n'
                  << HartreeFock::Loader::get_boys_cache_dir() << '\n';
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

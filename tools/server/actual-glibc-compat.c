// Actual fork: lets a Linux actual-server built on a newer distro run on an older
// glibc. The Actual client supports Ubuntu 22.04 (glibc 2.35), while the
// engine bundles are built on newer runners. Linked into actual-server only with
// ACI_PORTABLE_LINUX (tools/server/CMakeLists.txt), together with a static
// libstdc++/libgcc and -Wl,--wrap=fmod,--wrap=fmodf.
//
// - glibc 2.38 headers redirect strtol-family and sscanf calls made from C++
//   (g++ always defines _GNU_SOURCE) to __isoc23_* symbols that older glibc
//   lacks. These definitions satisfy them inside the binary with the C99
//   functions, which every glibc has (only 0b-prefixed input differs).
// - glibc 2.36 added arc4random, which a static libstdc++ may reference
//   (std::random_device).
// - glibc 2.38 gave fmod and fmodf a new default symbol version. Calls are
//   routed to the original version, which every glibc keeps exporting.

// This file must call the pre-C23 functions, so it must not see the C23
// redirects itself (CMake also compiles it with -std=gnu17 -U_GNU_SOURCE).
#undef _GNU_SOURCE

#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/random.h>
#include <unistd.h>

#if defined(__GLIBC_USE_C2X_STRTOL) && __GLIBC_USE_C2X_STRTOL
#error "actual-glibc-compat.c must be compiled without the C2X strtol redirects"
#endif

__attribute__((weak)) int __isoc23_sscanf(const char * str, const char * format, ...) {
    va_list args;
    va_start(args, format);
    const int result = vsscanf(str, format, args);
    va_end(args);
    return result;
}

__attribute__((weak)) long __isoc23_strtol(const char * nptr, char ** endptr, int base) {
    return strtol(nptr, endptr, base);
}

__attribute__((weak)) long long __isoc23_strtoll(const char * nptr, char ** endptr, int base) {
    return strtoll(nptr, endptr, base);
}

__attribute__((weak)) unsigned long __isoc23_strtoul(const char * nptr, char ** endptr, int base) {
    return strtoul(nptr, endptr, base);
}

__attribute__((weak)) unsigned long long __isoc23_strtoull(const char * nptr, char ** endptr, int base) {
    return strtoull(nptr, endptr, base);
}

static int aci_fill_random(unsigned char * bytes, size_t size) {
    size_t offset = 0;
    while (offset < size) {
        const ssize_t n = getrandom(bytes + offset, size - offset, 0);
        if (n > 0) {
            offset += (size_t) n;
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    if (offset == size) {
        return 0;
    }

    const int fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return -1;
    }
    while (offset < size) {
        const ssize_t n = read(fd, bytes + offset, size - offset);
        if (n > 0) {
            offset += (size_t) n;
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    close(fd);
    return offset == size ? 0 : -1;
}

__attribute__((weak)) uint32_t arc4random(void) {
    uint32_t value = 0;
    if (aci_fill_random((unsigned char *) &value, sizeof(value)) != 0) {
        abort();
    }
    return value;
}

#if defined(__x86_64__)
#    define ACI_GLIBC_BASE_VERSION "GLIBC_2.2.5"
#elif defined(__aarch64__)
#    define ACI_GLIBC_BASE_VERSION "GLIBC_2.17"
#endif

#ifdef ACI_GLIBC_BASE_VERSION
double aci_fmod_base(double x, double y);
float  aci_fmodf_base(float x, float y);
__asm__(".symver aci_fmod_base, fmod@" ACI_GLIBC_BASE_VERSION);
__asm__(".symver aci_fmodf_base, fmodf@" ACI_GLIBC_BASE_VERSION);

double __wrap_fmod(double x, double y);
float  __wrap_fmodf(float x, float y);

double __wrap_fmod(double x, double y) {
    return aci_fmod_base(x, y);
}

float __wrap_fmodf(float x, float y) {
    return aci_fmodf_base(x, y);
}
#endif

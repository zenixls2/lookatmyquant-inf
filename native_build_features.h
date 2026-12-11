#ifndef NATIVE_BUILD_FEATURES_H
#define NATIVE_BUILD_FEATURES_H
/* Release default, including consumers compiling outside the Python builder.
 * This never disables validation, transaction checks, or error reporting. */
#ifndef NATIVE_DISABLE_DEBUG
#define NATIVE_DISABLE_DEBUG 1
#endif
#if NATIVE_DISABLE_DEBUG != 0 && NATIVE_DISABLE_DEBUG != 1
#error "NATIVE_DISABLE_DEBUG must be 0 or 1"
#endif
#endif

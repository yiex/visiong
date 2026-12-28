// SPDX-License-Identifier: LGPL-3.0-or-later
#ifndef VISIONG_MODULES_INTERNAL_GUI_NUKLEAR_CONFIG_H
#define VISIONG_MODULES_INTERNAL_GUI_NUKLEAR_CONFIG_H

// Keep the drawing and font primitives private so the linker discards
// all unused third-party widgets and window management.
#if defined(__GNUC__)
#define NK_API extern __attribute__((visibility("hidden")))
#endif
#define NK_ZERO_COMMAND_MEMORY
#define NK_INCLUDE_FIXED_TYPES
#define NK_INCLUDE_STANDARD_IO
#define NK_INCLUDE_DEFAULT_ALLOCATOR
#define NK_INCLUDE_FONT_BAKING

#ifdef VISIONG_NUKLEAR_IMPLEMENTATION
#define NK_IMPLEMENTATION
#endif

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include "nuklear.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#ifdef VISIONG_NUKLEAR_IMPLEMENTATION
#undef NK_IMPLEMENTATION
#endif

#endif  // VISIONG_MODULES_INTERNAL_GUI_NUKLEAR_CONFIG_H

// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
#include "modules/internal/gui_nuklear_config.h"
#include <memory>
#include <vector>

namespace visiong::gui {
struct MaskGlyph {
    int width = 0, height = 0, x = 0, y = 0;
    float advance = 0;
    std::vector<nk_byte> mask;
};

// Shared, read-only system font pages. Only the requested glyphs are rasterized.
class UiFont {
public:
    UiFont();
    ~UiFont();
    const nk_user_font* load(float height,const char* path = nullptr);
    static const nk_user_font* variant(const nk_user_font* font,unsigned size);
    size_t bytes() const;
    size_t count() const;
    static const MaskGlyph* glyph(const nk_user_font* font,nk_rune codepoint);
private:
    struct Impl;
    std::unique_ptr<Impl> state;
};
}  // namespace visiong::gui
